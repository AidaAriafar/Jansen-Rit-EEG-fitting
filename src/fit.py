import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy import signal, stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
from mne_connectivity import envelope_correlation

import tdbrain_jr_fit_abg as jr
import tdbrain_jr_fit_cohort as old
from tdbrain_pilot import CHANNELS
from tdbrain_preprocess_cohort import find_recordings

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
dataset = Path(
    os.environ.get("TDBRAIN_DATA", Path.home() / "Downloads" / "TDBRAIN_Dataset_V3_1")
).expanduser()
OBJECTIVES = {"A": "1-r", "B": "MSE", "C": "0.7*(1-r)+0.3*MSE", "PSD": "PSD RMSE"}
SMOKE = "--smoke" in sys.argv
OUTPUT = PROJECT / "runs" / ("smoke" if SMOKE else "cohort")
FIGURES = OUTPUT / "figures"
SHARE = OUTPUT / "share_results"
EDGES = np.triu_indices(26, 1)
FS = 500
PHASES = ["fit", "held_out"]
SEEDS = [[42], [101]] if SMOKE else [[42, 43, 44], [101, 102, 103]]
SECONDS = [4, 4] if SMOKE else [20, 30]
FIXED = (100, 50, 1000.01)
PREPROCESSED = PROJECT / "preprocess_cohort"
LEAD_PATH = PROJECT / "leadfield_pilot/tdbrain_schaefer200_leadfield.npz"
REPO = PROJECT / "PyTepFit"
COUNTS, DISTANCES = [jr.load_matrix(REPO, k) for k in ("count", "distance")]
with np.load(LEAD_PATH) as lead:
    LEADFIELD = lead["leadfield"]
    assert (
        list(lead["channels"]) == CHANNELS
        and LEADFIELD.shape == (26, 200)
        and np.allclose(LEADFIELD.mean(0), 0, atol=1e-10)
    )
    assert np.all(np.linalg.norm(LEADFIELD, axis=0) > 0)


def log(*msg):
    print(datetime.now().isoformat(timespec="seconds"), *msg, flush=True)


def write(p, s):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(s)
    t.replace(p)


def table(name, rows):
    df = pd.DataFrame(rows)
    write(OUTPUT / (name + ".csv"), df.to_csv(index=False, float_format="%.16g"))
    return df


def dump(name, d):
    write(
        OUTPUT / (name + ".json"),
        json.dumps(d, indent=2, allow_nan=False, default=lambda v: v.item()) + "\n",
    )


def valid(x):
    if not np.isfinite(x).all() or (x.std(-1) <= 1e-15).any():
        raise ValueError("Nonfinite or flat signal")


def aec(z, mode="corrected"):
    amp = np.abs(z)
    valid(amp)
    if mode == "plain":
        return np.corrcoef(amp)[EDGES]
    a = np.empty((26, 26))
    for i, r in enumerate(z):
        prod = (z * r.conj()).imag
        if mode == "legacy":
            y = np.abs(z.imag - prod / amp[i].var() * r.imag)
        else:
            y = np.abs(
                prod
                / (
                    amp[i] + 1e-12
                    if mode == "synthetic"
                    else np.maximum(amp[i], np.finfo(float).tiny)
                )
            )
        y[i] = amp[i]
        valid(y)
        y -= y.mean(1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        a[i] = y @ y[i]
    return ((a + a.T) / 2)[EDGES]


def analytic(x, fs):
    valid(x)
    return signal.hilbert(
        signal.sosfiltfilt(
            signal.butter(4, [8, 13], fs=fs, btype="bandpass", output="sos"), x
        )
    )


def validate():
    import alpha_fc_check as diag

    result = subprocess.check_output(
        [sys.executable, str(ROOT / "alpha_fc_check.py")], text=True
    )
    write(OUTPUT / "diagnostic.log", result)
    log(result.strip())
    rows = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(26, 14500)) * 1e-6
        cases = {"noise": x}
        if seed == 0:
            t = np.arange(14500) / 250
            osc = np.sin(
                2 * np.pi * rng.uniform(9, 12, (26, 1)) * t + rng.uniform(0, 6, (26, 1))
            )

            def mod(n):
                return 1 + 0.8 * np.sin(2 * np.pi * rng.uniform(0.15, 0.65, (n, 1)) * t)

            cases.update(
                oscillations=osc * mod(26),
                shared_envelope=osc * mod(1),
                instant_mixing=x + 0.85 * x[:1],
            )
        for case, data in cases.items():
            z = analytic(data, 250)
            v = aec(z)
            ref = (
                envelope_correlation(
                    z[None],
                    orthogonalize="pairwise",
                    log=False,
                    absolute=False,
                    verbose=False,
                )
                .get_data(output="dense")
                .reshape(26, 26)[EDGES]
            )
            err = np.max(abs(v - ref))
            assert err < 1e-9 and np.allclose(
                v, diag.envelope_matrix(z)[EDGES], atol=1e-10
            )
            for method in ["legacy", "synthetic", "corrected", "plain"]:
                e = aec(z, method)
                rows.append(
                    dict(
                        case=case,
                        seed=seed,
                        method=method,
                        mean=e.mean(),
                        sd=e.std(),
                        minimum=e.min(),
                        maximum=e.max(),
                        negative=(e < 0).mean(),
                        corrected_mne_max_error=err,
                    )
                )
    df = table("fc_estimator_validation", rows)
    noise = df[df.case == "noise"].groupby("method")["mean"].mean()
    assert (
        0.45 < noise.legacy < 0.6
        and abs(noise.corrected) < 0.025
        and abs(noise.synthetic) < 0.025
    )
    assert (
        df[(df.case == "shared_envelope") & (df.method == "corrected")]["mean"].iloc[0]
        > 0.25
    )
    try:
        aec(np.zeros((26, 500), complex))
    except ValueError:
        pass
    else:
        raise AssertionError("flat signal accepted")
    x = jr.simulate(COUNTS, DISTANCES, 1, 2, 42, *FIXED)[0]
    y = old.simulate(COUNTS, DISTANCES, 1, 2, 42, 220, 50, 10, True)[0]
    assert np.array_equal(x, y)
    log(
        "Validation passed",
        noise.to_dict(),
        "max MNE error",
        df.corrected_mne_max_error.max(),
    )
    return df


def extract(runs, real):
    windows = []
    spectra = []
    for x in runs:
        valid(x)
        x = signal.sosfiltfilt(
            signal.butter(4, [1, 40], fs=FS, btype="bandpass", output="sos"), x
        )
        x -= x.mean(0)
        z = analytic(x, FS)
        for j in range(FS, x.shape[1] - 5 * FS + 1, 2 * FS):
            w = z[:, j : j + 4 * FS]
            windows.append(
                [
                    aec(w, k)
                    for k in (
                        ["corrected", "legacy", "plain"] if real else ["corrected"]
                    )
                ]
            )
            spectra.append(
                signal.welch(x[:, j : j + 4 * FS], fs=FS, nperseg=4 * FS)[1][:, 8:141]
            )
    fc = np.mean(windows, axis=0)
    ps = np.mean(spectra, axis=0)
    valid(fc)
    valid(ps)
    if np.max(abs(fc)) > 1.000001 or ps.min() <= 0:
        raise ValueError("Invalid features")
    return fc, ps


def empirical(sub, path):
    raw = mne.io.read_raw_bdf(path, preload=False, verbose="ERROR")
    assert raw.info["sfreq"] == 500
    names = {c.strip().lower(): c for c in raw.ch_names}
    x = raw.get_data(picks=[names[c.lower()] for c in CHANNELS]) * 1e6
    n = x.shape[1] // FS
    split = int(0.6 * n)
    qc = pd.read_csv(PREPROCESSED / sub / "qc_seconds.csv")
    assert len(qc) == n and np.array_equal(qc.block == "fit", np.arange(n) < split)
    bad = qc.excluded_with_margin.to_numpy(bool)
    fc = []
    ps = []
    meta = []
    with np.load(PREPROCESSED / sub / "pilot_spectra.npz") as prev:
        for ph, start, stop in zip(PHASES, [0, split], [split, n]):
            edges = (
                np.flatnonzero(np.diff(np.r_[False, ~bad[start:stop], False])) + start
            )
            runs = [(a, b) for a, b in edges.reshape(-1, 2) if b - a >= 6]
            starts = [j for a, b in runs for j in range(a + 1, b - 4, 2)]
            assert np.array_equal(
                np.array(starts) * FS, prev[ph + "_window_start_sample"]
            )
            f, p = extract([x[:, a * FS : b * FS] for a, b in runs], True)
            np.testing.assert_allclose(
                p, prev[ph + "_psd_uv2_per_hz"].mean(0)[:, 8:141], rtol=1e-7, atol=1e-12
            )
            fc.append(f)
            ps.append(p)
            meta.append(
                [
                    stop - start,
                    int(bad[start:stop].sum()),
                    len(runs),
                    len(starts),
                    len(set(k for j in starts for k in range(j, j + 4))),
                ]
            )
    return np.array(fc), np.array(ps), np.array(meta)


def simulate(param, phase, seed):
    x, fs, _, _ = jr.simulate(COUNTS, DISTANCES, SECONDS[phase] + 2, 2, seed, *param)
    valid(x)
    assert fs == 1000 and np.abs(x).max() < 1e5
    eeg = signal.resample_poly(LEADFIELD @ x, 1, 2, axis=-1)
    f, p = extract([eeg], False)
    return f[0], p, np.array([np.std(eeg), np.max(abs(x))])


def task(cache, key, args):
    path = Path(cache) / (hashlib.sha256(repr(key).encode()).hexdigest() + ".npz")
    real = isinstance(key, str)
    if path.exists():
        try:
            with np.load(path) as d:
                f, p, m = [d[k] for k in ("fc", "power", "meta")]
                assert d["key"].item() == repr(key)
                assert f.shape == ((2, 3, 325) if real else (325,)) and p.shape == (
                    (2, 26, 133) if real else (26, 133)
                )
                valid(f)
                valid(p)
                assert p.min() > 0 and abs(f).max() <= 1.000001 and np.isfinite(m).all()
                return f, p, m, 0
        except Exception:
            pass
    start = time.monotonic()
    f, p, m = empirical(key, args) if real else simulate(*key)
    t = path.with_suffix(".tmp.npz")
    np.savez(t, key=repr(key), fc=f, power=p, meta=m)
    t.replace(path)
    return f, p, m, time.monotonic() - start


def batch(pool, cache, jobs, label):
    futures = {pool.submit(task, cache, k, v): k for k, v in jobs.items()}
    result = {}
    times = []
    for i, future in enumerate(as_completed(futures), 1):
        k = futures[future]
        f, p, m, elapsed = future.result()
        result[k] = (f, p, m)
        if elapsed:
            times.append(elapsed)
        if i % 5 == 0 or i == len(jobs) or i == 1:
            rate = np.mean(times) if times else 0
            log(
                label,
                i,
                "/",
                len(jobs),
                f"{rate:.2f} s/job, stage ETA {(len(jobs) - i) * rate / 120:.1f} min",
            )
    return result


def bank(pool, cache, grid, phase):
    jobs = {(p, phase, s): None for p in grid for s in SEEDS[phase]}
    raw = batch(pool, cache, jobs, PHASES[phase])
    return {
        p: tuple(
            np.mean([raw[p, phase, s][j] for s in SEEDS[phase]], axis=0) for j in (0, 1)
        )
        for p in grid
    }


def metrics(x, y):
    d = x - y
    r = np.corrcoef(x, y)[0, 1]
    if not np.isfinite(r):
        raise ValueError("Undefined edge correlation")
    return dict(
        r=r, mse=np.mean(d * d), rmse=np.sqrt(np.mean(d * d)), mae=np.mean(abs(d))
    )


def db(p):
    return 10 * np.log10(p)


def score(obs, pred, offset=None):
    f, p = obs
    v, q = pred
    delta = db(p) - db(q)
    if offset is None:
        offset = delta.mean()
    return dict(
        **metrics(f, v), psd_db=np.sqrt(np.mean((delta - offset) ** 2)), offset=offset
    )


def describe(v):
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(
        mean=np.mean(v),
        sd=np.std(v, ddof=1),
        median=q[2],
        iqr=q[3] - q[1],
        q1=q[1],
        q3=q[3],
        p05=q[0],
        p95=q[4],
        minimum=np.min(v),
        maximum=np.max(v),
        negative=np.mean(np.asarray(v) < 0),
    )


def select(ids, data, grids, fit):
    rows = []
    for sub in ids:
        f, p, _ = data[sub]
        scores = {k: score((f[0, 0], p[0]), v) for k, v in fit.items()}
        for name, grid in grids.items():
            for objective in ["fixed"] if name == "fixed" else OBJECTIVES:

                def loss(k):
                    s = scores[k]
                    return dict(
                        A=1 - s["r"],
                        B=s["mse"],
                        C=0.7 * (1 - s["r"]) + 0.3 * s["mse"],
                        PSD=s["psd_db"],
                        fixed=0,
                    )[objective]

                k = min(grid, key=loss)
                rows.append(
                    dict(
                        subject_id=sub,
                        grid=name,
                        objective=objective,
                        model=name + "_" + objective,
                        a=k[0],
                        b=k[1],
                        g=k[2],
                        effective_a=k[0] + 1,
                        effective_b=k[1] + 1,
                        **{"fit_" + m: v for m, v in scores[k].items()},
                    )
                )
    table("participant_parameters", rows)
    return rows


MET = ["r", "mse", "rmse", "mae", "psd_db"]


def evaluate(ids, data, rows, held):
    predictions = []
    for row in rows:
        f, p, _ = data[row["subject_id"]]
        pred = held[row["a"], row["b"], row["g"]]
        row.update(score((f[1, 0], p[1]), pred, row["fit_offset"]))
        if row["model"] == "original_C":
            predictions.append(pred[0])
    df = table("cross_metric_results", rows)
    for k in ("original", "expanded", "uncoupled", "fixed"):
        table(k + "_grid_results", df[df.grid == k])
    fc, power, meta = [np.stack([data[s][j] for s in ids]) for j in range(3)]
    order = np.random.default_rng(907).permutation(len(ids))
    other = dict(zip(order, np.roll(order, 1)))
    bas = []
    rel = []
    dur = []
    for i, sub in enumerate(ids):
        target = (fc[i, 1, 0], power[i, 1])
        train = (fc[i, 0, 0], power[i, 0])
        mask = np.arange(len(ids)) != i
        vs = fc[mask, 0, 0]
        avg = vs.mean(0), power[mask, 0].mean(0)
        fisher = np.tanh(np.arctanh(np.clip(vs, -0.999999999, 0.999999999)).mean(0))
        j = other[i]
        for name, pred in [
            ("self", train),
            ("population", avg),
            ("fisher", (fisher, avg[1])),
            ("raw", avg),
            ("mismatch", (fc[j, 0, 0], power[j, 0])),
        ]:
            off = 0 if name in ("raw", "self") else score(train, pred)["offset"]
            bas.append(dict(subject_id=sub, model=name, **score(target, pred, off)))
        for k, method in enumerate(["corrected", "legacy", "plain"]):
            a, b = fc[i, :, k]
            rel.append(
                dict(
                    subject_id=sub,
                    method=method,
                    **metrics(a, b),
                    **{
                        ph + "_" + m: v
                        for ph, x in zip(PHASES, [a, b])
                        for m, v in describe(x).items()
                    },
                )
            )
        for ph, m in zip(PHASES, meta[i]):
            dur.append(
                dict(
                    subject_id=sub,
                    block=ph,
                    **dict(
                        zip(
                            [
                                "total_s",
                                "excluded_margin_s",
                                "runs",
                                "windows",
                                "usable_s",
                            ],
                            m,
                        )
                    ),
                )
            )
    table("usable_durations", dur)
    reliability = table("empirical_fc_reliability", rel)
    base = table("population_fc_baseline", bas)
    all_scores = pd.concat([base, df], ignore_index=True)
    table("all_scores", all_scores)
    return df, all_scores, reliability, fc, np.array(predictions)


def statistics(df, all_scores, rel, fc):
    summary = {
        "n": df.subject_id.nunique(),
        "smoke": SMOKE,
        "held": {},
        "train": {},
        "reliability": {},
        "edges": {},
    }
    groups = {
        k: d.set_index("subject_id").sort_index()
        for k, d in all_scores.groupby("model")
    }
    for k, d in groups.items():
        summary["held"][k] = {m: describe(d[m].to_numpy()) for m in MET}
        if "fit_r" in d and d.fit_r.notna().all():
            summary["train"][k] = {m: describe(d["fit_" + m].to_numpy()) for m in MET}
    for i, k in enumerate(["corrected", "legacy", "plain"]):
        summary["reliability"][k] = {
            m: describe(rel.loc[rel.method == k, m].to_numpy()) for m in MET[:-1]
        }
        summary["edges"][k] = {
            ph: describe(fc[:, j, i].ravel()) for j, ph in enumerate(PHASES)
        }
    tests = []
    rng = np.random.default_rng(651)
    ix = rng.integers(0, summary["n"], (5000, summary["n"]))
    for grid in ["original", "expanded"]:
        a = grid + "_C"
        refs = [
            "population",
            "fisher",
            "self",
            "mismatch",
            "fixed_fixed",
            "uncoupled_C",
            grid + "_A",
            grid + "_B",
            grid + "_PSD",
        ]
        if grid == "expanded":
            refs.append("original_C")
        for b in refs:
            for m in MET:
                diff = (groups[a][m] - groups[b][m]).to_numpy() * (
                    1 if m == "r" else -1
                )
                diff = np.round(diff, 14)
                ci = np.percentile(diff[ix].mean(1), [2.5, 97.5])
                w, p = (
                    stats.wilcoxon(diff, alternative="two-sided", method="asymptotic")
                    if np.any(diff)
                    else (0.0, 1.0)
                )
                tests.append(
                    dict(
                        model=a,
                        reference=b,
                        metric=m,
                        primary=a == "original_C" and b == "population" and m == "r",
                        wins=sum(diff > 0),
                        ties=sum(diff == 0),
                        losses=sum(diff < 0),
                        mean_gain=diff.mean(),
                        median_gain=np.median(diff),
                        sd_gain=diff.std(ddof=1),
                        iqr_gain=stats.iqr(diff),
                        lower=ci[0],
                        upper=ci[1],
                        W=w,
                        p=p,
                    )
                )
    sec = sorted([t for t in tests if not t["primary"]], key=lambda t: t["p"])
    adj = 0.0
    for i, t in enumerate(sec):
        adj = max(adj, min(1.0, t["p"] * (len(sec) - i)))
        t["p_adjusted"] = adj
    tests[0]["p_adjusted"] = tests[0]["p"]
    summary["primary"] = tests[0]
    table("statistical_comparisons", tests)
    return summary


FIGS = [
    "noise",
    "empirical",
    "distributions",
    "reliability",
    "prediction",
    "baselines",
    "parameters",
    "generalization",
    "cross_metric",
]


def plots(val, df, all_scores, rel, fc, pred):
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.prop_cycle": plt.cycler(
                color=["#117773", "#ce632c", "#3d558c", "#872951"]
            ),
        }
    )

    def save(name):
        plt.savefig(FIGURES / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close()

    def boxes(ax, arr, labels, ylabel):
        ax.boxplot(
            arr,
            tick_labels=labels,
            patch_artist=True,
            boxprops={"facecolor": "#c3e6e3"},
            medianprops={"color": "#9e3731"},
            showfliers=False,
        )
        for i, v in enumerate(arr):
            ax.scatter(
                i + 1 + np.random.default_rng(i).uniform(-0.15, 0.15, len(v)),
                v,
                s=6,
                alpha=0.45,
                color="#174467",
            )
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.15)

    def maps(vecs, labels, name):
        fig, axes = plt.subplots(
            1, len(labels), figsize=(4 * len(labels), 4), layout="constrained"
        )
        lim = max(np.max(abs(v)) for v in vecs)
        for ax, v, label in zip(axes, vecs, labels):
            mat = np.zeros((26, 26))
            mat[EDGES] = v
            mat += mat.T
            np.fill_diagonal(mat, np.nan)
            im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim)
            ax.set(xticks=range(26), yticks=range(26), title=label)
            ax.set_xticklabels(CHANNELS, rotation=90, fontsize=6)
            ax.set_yticklabels(CHANNELS, fontsize=6)
        fig.colorbar(im, ax=axes, shrink=0.65, label="Mean edge correlation")
        save(name)

    n = val[val.case == "noise"]
    fig, ax = plt.subplots(figsize=(6, 3))
    boxes(
        ax,
        [d["mean"] for _, d in n.groupby("method")],
        sorted(n.method.unique()),
        "Mean AEC across 325 edges",
    )
    ax.set_title("Independent noise · 20 realizations")
    save("noise")
    names = ["corrected", "legacy", "plain"]
    maps(
        fc[:, 0].mean(0),
        ["Corrected fit", "Legacy fit", "Conventional fit"],
        "empirical",
    )
    maps(
        [fc[:, 1, 0].mean(0), pred.mean(0)],
        ["Empirical held-out", "Grid C held-out"],
        "prediction",
    )
    fig, ax = plt.subplots(figsize=(6, 3))
    for j, k in enumerate(names):
        ax.hist(
            fc[:, 0, j].ravel(),
            bins=np.linspace(-1, 1, 101),
            density=True,
            histtype="step",
            lw=1.6,
            label=k,
        )
    ax.legend()
    ax.set(xlabel="Fit edge correlation", ylabel="Density")
    save("distributions")
    fig, ax = plt.subplots(figsize=(5, 3))
    boxes(
        ax, [rel[rel.method == k].r for k in names], names, "Fit vs held-out Pearson r"
    )
    save("reliability")
    models = [
        "self",
        "population",
        "fisher",
        "mismatch",
        "fixed_fixed",
        "uncoupled_C",
        "original_C",
        "expanded_C",
    ]
    labels = ["Self", "LOO", "Fisher", "Mismatch", "Fixed", "g = 0", "Grid", "Expanded"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), layout="constrained")
    for ax, m in zip(axes, ["r", "rmse"]):
        boxes(
            ax,
            [all_scores[all_scores.model == k][m] for k in models],
            labels,
            "Held-out FC " + m,
        )
    save("baselines")
    fig, axes = plt.subplots(2, 3, figsize=(9, 5), layout="constrained")
    fig2, ax2 = plt.subplots(figsize=(4, 4))
    for i, k in enumerate(["original_C", "expanded_C"]):
        d = df[df.model == k]
        for ax, m in zip(axes[i], "abg"):
            ax.hist(d[m], bins=12, color=["#117773", "#3d558c"][i])
            ax.set(xlabel=k + " · " + m, ylabel="Participants")
        ax2.scatter(d.fit_r, d.r, label=k, s=15, alpha=0.65)
    plt.figure(fig.number)
    save("parameters")
    plt.figure(fig2.number)
    lim = [
        min(ax2.get_xlim()[0], ax2.get_ylim()[0]),
        max(ax2.get_xlim()[1], ax2.get_ylim()[1]),
    ]
    ax2.plot(lim, lim, "--", color="gray")
    ax2.set(xlabel="Fit r", ylabel="Held-out r", xlim=lim, ylim=lim)
    ax2.legend()
    save("generalization")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), layout="constrained")
    for ax, m, y in zip(
        axes, ["r", "psd_db"], ["Held-out FC r", "Held-out PSD RMSE (dB)"]
    ):
        boxes(
            ax,
            [
                df[df.model == k][m]
                for k in ["original_C", "original_PSD", "expanded_C", "expanded_PSD"]
            ],
            ["Grid C", "Grid PSD", "Ext C", "Ext PSD"],
            y,
        )
    save("cross_metric")


def report(summary, val, df):
    s = summary
    t = s["primary"]
    noise = val[val.case == "noise"].groupby("method")["mean"].mean()
    s["noise"] = noise.to_dict()
    s["mne_max_error"] = val.corrected_mne_max_error.max()
    dur = pd.read_csv(OUTPUT / "usable_durations.csv")
    s["duration_s"] = {
        k: describe(d.usable_s.to_numpy()) for k, d in dur.groupby("block")
    }
    s["parameters"] = {
        k: {m: describe(d[m].to_numpy()) for m in ["a", "b", "g"]}
        for k, d in df.groupby("model")
    }
    dump("summary", s)
    lines = [
        "# Alpha connectivity and spectral prediction"
        + (" · smoke test only" if SMOKE else ""),
        "",
        f"Across {s['n']} participants, the original connected grid with objective C had a mean paired held-out Pearson advantage of {t['mean_gain']:+.4f} over the leave-one-out fit mean (95% bootstrap interval {t['lower']:+.4f} to {t['upper']:+.4f}). Wins, ties and losses were {t['wins']}, {t['ties']} and {t['losses']}. Two-sided paired Wilcoxon p = {t['p']:.4g}.",
        "",
        "## Held-out performance",
        "",
        "| Model | Fit r | Mean r | Median r | MSE | RMSE | MAE | Median PSD RMSE (dB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, d in s["held"].items():
        tr = ("%.4f" % s["train"][k]["r"]["mean"]) if k in s["train"] else "—"
        lines.append(
            f"| {k} | {tr} | {d['r']['mean']:.4f} | {d['r']['median']:.4f} | {d['mse']['mean']:.5f} | {d['rmse']['mean']:.5f} | {d['mae']['mean']:.5f} | {d['psd_db']['median']:.3f} |"
        )
    lines += [
        "",
        "FC error columns are participant means. The raw row repeats population FC with the PSD offset disabled. Fisher changes only FC. Self uses the same participant’s fit block. Mismatch uses a seeded permutation with no self matches. Fixed JR uses nominal a = 100, b = 50 and effective g = 1000.01.",
        "",
        "## Diagnostics",
        "",
        f"Median usable fit and held-out durations were {s['duration_s']['fit']['median']} and {s['duration_s']['held_out']['median']} seconds.",
        "",
        f"Independent noise mean edges were {noise.legacy:.5f} with the empirical notebook formula, {noise.synthetic:.5f} with the simulation formula and {noise.corrected:.5f} after correction. The largest absolute deviation from signed pairwise MNE was {s['mne_max_error']:.3g}. The legacy bias makes absolute error comparisons across protocols misleading.",
        "",
    ]
    for k, d in s["reliability"].items():
        lines.append(
            f"- {k} mean temporal reliability r = {d['r']['mean']:.4f}, median = {d['r']['median']:.4f}."
        )
    lines += [
        "",
        "## Method and limits",
        "",
        "Session-1 restEC data use the saved 150 µV and 0.5 µV peak-to-peak rejection flags and one-second margins. Each continuous run within the 60/40 split receives separate zero-phase fourth-order 1–40 Hz filtering, average reference and 8–13 Hz SOS filtering for analytic amplitudes. Both streams drop one second per edge and average signed bidirectional AEC over four-second windows stepped by two seconds. Each edge has equal weight. No discontinuous signals are joined. Welch power uses the same windows and is averaged before dB conversion. A single fit-derived offset applies across 26 channels and 133 bins from 2–35 Hz.",
        "",
        f"After two seconds of burn-in, each seed contributes {SECONDS[0]} fit or {SECONDS[1]} evaluation seconds. Means across independent seeds define candidate features. A minimizes 1−r, B minimizes MSE, C minimizes 0.7(1−r) + 0.3 MSE. PSD minimizes aligned RMSE on the same candidates. Original and expanded searches share the original candidates. A separate g = 0 grid is fitted independently. All selections precede evaluation. The expanded search is secondary.",
        "",
        "Positive paired gains favor the listed model. Intervals use 5,000 participant resamples of paired mean gains. Wilcoxon tests use two-sided asymptotic inference, differences rounded to 14 decimals and Holm correction across all secondary tests. Intervals condition on predictions and do not account for shared training participants across leave-one-out predictions.",
    ]
    write(OUTPUT / "analysis.md", "\n".join(lines) + "\n")
    SHARE.mkdir(exist_ok=True)
    (SHARE / "figures").mkdir(exist_ok=True)
    for name in ["analysis.md", "summary.json", "statistical_comparisons.csv"] + [
        "figures/" + k + ".png" for k in FIGS
    ]:
        shutil.copyfile(OUTPUT / name, SHARE / name)
    for k, n in [
        ("original_grid_results", 4),
        ("expanded_grid_results", 4),
        ("participant_parameters", 13),
        ("cross_metric_results", 13),
        ("empirical_fc_reliability", 3),
        ("population_fc_baseline", 5),
        ("usable_durations", 2),
    ]:
        d = pd.read_csv(OUTPUT / (k + ".csv"))
        assert (
            len(d) == n * s["n"]
            and d.subject_id.nunique() == s["n"]
            and np.isfinite(d.select_dtypes("number")).all().all()
        )
    for path in SHARE.rglob("*"):
        if path.is_file():
            assert path.stat().st_size > 100
            if path.suffix == ".png":
                assert plt.imread(path).shape[0] > 500
            else:
                assert "sub-" not in path.read_text()
    for file in [
        "experiment_config.json",
        "cohort_comparison.csv",
        "fc_estimator_validation.csv",
    ]:
        assert (OUTPUT / file).stat().st_size > 0
    assert (
        np.isfinite(
            pd.read_csv(OUTPUT / "statistical_comparisons.csv").select_dtypes("number")
        )
        .all()
        .all()
    )


def main():
    start = time.monotonic()
    log("Preparing", OUTPUT)
    FIGURES.mkdir(exist_ok=True)
    q = pd.read_csv(PREPROCESSED / "cohort_qc.csv").set_index("subject_id")
    cohort = set(q[q.status == "pass"].index)
    if len(cohort) < 4:
        raise ValueError("At least four QC-passing recordings are required.")
    ids = sorted(cohort)[:4] if SMOKE else sorted(cohort)
    q["in_analysis"] = q.index.isin(ids)
    table("cohort_comparison", q.reset_index())
    matches = find_recordings(dataset, set(ids))
    assert all(len(matches[s]) == 1 for s in ids)
    paths = {s: matches[s][0] for s in ids}
    extra = stats.qmc.scale(
        stats.qmc.Sobol(3, scramble=True, seed=139).random_base2(6),
        [60, 30, 100],
        [160, 80, 1500],
    ).tolist()
    grid = [FIXED, jr.GRID[0]] if SMOKE else list(jr.GRID)
    grids = dict(
        original=grid,
        expanded=grid + list(map(tuple, extra[:1] if SMOKE else extra)),
        uncoupled=list(jr.CONTROL[:2] if SMOKE else jr.CONTROL),
        fixed=[FIXED],
    )
    candidates = grids["expanded"] + grids["uncoupled"]
    assert len(set(candidates)) == (5 if SMOKE else 82)
    cfg = dict(
        smoke=SMOKE,
        grids=grids,
        seeds=SEEDS,
        usable_seconds=SECONDS,
        burn=2,
        drive=220,
        mix=10,
        rate_offsets=[1, 1],
        workers=2,
        blas_threads=1,
        fs=500,
        alpha=[8, 13],
        psd=[2, 35],
        window_s=4,
        step_s=2,
        channels=CHANNELS,
        split=0.6,
        primary="original_C vs population held-out Pearson",
        objectives=list(OBJECTIVES.values()),
        objective_names=list(OBJECTIVES),
        sobol_seed=139,
        bootstrap_seed=651,
        mismatch_seed=907,
        participants=len(ids),
        figures=FIGS,
    )
    h = hashlib.sha256(json.dumps(cfg).encode())
    for file in [
        ROOT / "alpha_fc_check.py",
        Path(__file__),
        Path(jr.__file__),
        Path(old.__file__),
        PROJECT / "requirements.txt",
        LEAD_PATH,
        PREPROCESSED / "cohort_qc.csv",
        *sorted((REPO / "data").glob("Schaefer2018_200Parcels_7Networks_*.csv")),
    ]:
        h.update(file.read_bytes())
    for s, path in paths.items():
        h.update((PREPROCESSED / s / "qc_seconds.csv").read_bytes())
        h.update(str((path, path.stat().st_size, path.stat().st_mtime_ns)).encode())
    cfg["cache_id"] = h.hexdigest()
    dump("experiment_config", cfg)
    cache = OUTPUT / "cache" / h.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    val = validate()
    with ProcessPoolExecutor(max_workers=2) as pool:
        data = batch(pool, cache, paths, "EEG")
        fit = bank(pool, cache, candidates, 0)
        rows = select(ids, data, grids, fit)
        winners = sorted(set((v["a"], v["b"], v["g"]) for v in rows))
        log("Locked selections. Evaluation candidates", len(winners))
        held = bank(pool, cache, winners, 1)
    df, all_scores, rel, fc, pred = evaluate(ids, data, rows, held)
    summary = statistics(df, all_scores, rel, fc)
    plots(val, df, all_scores, rel, fc, pred)
    report(summary, val, df)
    log("Validated outputs. Elapsed seconds", round(time.monotonic() - start, 1))
    write(OUTPUT / "COMPLETED", datetime.now().isoformat() + "\n")


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    lock = open(OUTPUT / "run.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(73)
    for k in ["COMPLETED", "FAILED"]:
        (OUTPUT / k).unlink(missing_ok=True)
    try:
        main()
    except BaseException:
        write(OUTPUT / "FAILED", traceback.format_exc())
        raise
