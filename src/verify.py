import argparse
import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

PROJECT = Path(__file__).resolve().parents[1]


def read(k):
    return pd.read_csv(k + ".csv")


def eq(a, b):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), atol=2e-11, rtol=2e-10
    )


def desc(x):
    x = np.asarray(x).flatten()
    a, b, c, d, e = np.quantile(x, [0.05, 0.25, 0.5, 0.75, 0.95])
    return dict(
        mean=x.mean(),
        sd=x.std(ddof=1),
        median=c,
        iqr=d - b,
        q1=b,
        q3=d,
        p05=a,
        p95=e,
        minimum=x.min(),
        maximum=x.max(),
        negative=(x < 0).mean(),
    )


def check(d, v):
    for k, x in desc(v).items():
        eq(d[k], x)


def compare(d, f):
    for k, value in f.items():
        eq(d[k], value)


def fc(x, y):
    d = x - y
    return dict(
        r=np.dot(x - x.mean(), y - y.mean())
        / np.linalg.norm(x - x.mean())
        / np.linalg.norm(y - y.mean()),
        mae=np.mean(abs(d)),
        rmse=np.linalg.norm(d) / np.sqrt(d.size),
        mse=np.mean(d * d),
    )


def check_counts(cfg, summary, cohort, reference):
    ids = sorted(cohort.loc[cohort.in_analysis, "subject_id"])
    n = len(ids)
    assert n > 1 and n == len(set(ids)) == cfg["participants"] == summary["n"]
    passing = sorted(cohort.loc[cohort.status == "pass", "subject_id"])
    assert ids == (passing[:n] if cfg["smoke"] else passing)
    objectives = cfg.get("objective_names", ["A", "B", "C", "PSD"])
    assert len(cfg["objectives"]) == len(objectives)
    grids = {
        grid: [
            f"{grid}_{obj}" for obj in (["fixed"] if grid == "fixed" else objectives)
        ]
        for grid in cfg["grids"]
    }
    models = [model for group in grids.values() for model in group]
    baselines = ["self", "population", "raw", "fisher", "mismatch"]
    if reference:
        assert not cfg["smoke"] and n == 102, "Expected the full 102-person run"
        assert n * len(models) == 1326 and n * (len(models) + len(baselines)) == 1836
    return ids, grids, models, baselines


def verify(reference):
    s = json.loads(Path("summary.json").read_text())
    cfg = json.loads(Path("experiment_config.json").read_text())
    ids, grids, models, baselines = check_counts(
        cfg, s, read("cohort_comparison"), reference
    )
    n = len(ids)

    def scores_for(file, names):
        scores = read(file).set_index(["subject_id", "model"]).sort_index()
        expected = pd.MultiIndex.from_product(
            [ids, sorted(names)], names=scores.index.names
        )
        pd.testing.assert_index_equal(scores.index, expected)
        return scores

    all_scores = scores_for("all_scores", models + baselines)
    cross_scores = scores_for("cross_metric_results", models)
    for file, names in {
        "cross_metric_results": models,
        "population_fc_baseline": baselines,
        "participant_parameters": models,
        **{grid + "_grid_results": names for grid, names in grids.items()},
    }.items():
        d = cross_scores if file == "cross_metric_results" else scores_for(file, names)
        pd.testing.assert_frame_equal(
            d, all_scores.loc[d.index, d.columns], check_dtype=False
        )
    if reference:
        published = (
            pd.read_csv(PROJECT / "results/held_out.csv")
            .set_index("model")
            .sort_index()
        )
        grouped = all_scores.groupby(level="model")
        pd.testing.assert_index_equal(grouped.size().index, published.index)
        for actual, column in [
            (grouped.size(), "n"),
            (grouped.r.mean(), "mean_fc_r"),
            (grouped.r.median(), "median_fc_r"),
            (grouped.mse.mean(), "mean_fc_mse"),
            (grouped.psd_db.median(), "median_psd_rmse_db"),
        ]:
            np.testing.assert_allclose(actual, published[column], rtol=0, atol=5.01e-7)
    for name, d in all_scores.groupby(level=1):
        for part, prefix in [("held", ""), ("train", "fit_"), ("parameters", "")]:
            for m, z in s[part].get(name, {}).items():
                check(z, d[prefix + m])
    val = read("fc_estimator_validation")
    compare(s["noise"], val[val.case == "noise"].groupby("method")["mean"].mean())
    eq(s["mne_max_error"], val.corrected_mne_max_error.max())
    cache = {}
    for p in Path("cache", cfg["cache_id"][:20]).glob("*.npz"):
        with np.load(p) as a:
            cache[ast.literal_eval(a["key"].item())] = a["fc"], a["power"], a["meta"]
    assert set(ids).issubset(cache)
    connectivity, spectra, durations = [
        np.stack([cache[i][j] for i in ids]) for j in range(3)
    ]
    rel = read("empirical_fc_reliability").set_index(["subject_id", "method"])
    dur = read("usable_durations").set_index(["subject_id", "block"])
    for j, ph in enumerate(["fit", "held_out"]):
        eq(dur.xs(ph, level=1).loc[ids], durations[:, j])
        check(s["duration_s"][ph], durations[:, j, -1])
        for k, m in enumerate(["corrected", "legacy", "plain"]):
            check(s["edges"][m][ph], connectivity[:, j, k])
            for i, sub in enumerate(ids):
                compare(
                    rel.loc[sub, m],
                    {ph + "_" + n: x for n, x in desc(connectivity[i, j, k]).items()},
                )

    def metric(i, j, x, y, off=None):
        z = 10 * np.log10(spectra[i, j] / y)
        if off is None:
            off = z.mean()
        return dict(
            **fc(connectivity[i, j, 0], x),
            offset=off,
            psd_db=np.sqrt(np.mean((z - off) ** 2)),
        )

    banks = []
    for j, seeds in enumerate(cfg["seeds"]):
        params = {k[0] for k in cache if isinstance(k, tuple) and k[1] == j}
        banks.append(
            {
                p: [np.mean([cache[p, j, b][t] for b in seeds], 0) for t in range(2)]
                for p in params
            }
        )
    perm = np.random.default_rng(cfg["mismatch_seed"]).permutation(n)
    other = dict(zip(perm, np.roll(perm, 1)))
    for i, sub in enumerate(ids):
        for k, m in enumerate(["corrected", "legacy", "plain"]):
            compare(rel.loc[sub, m], fc(*connectivity[i, :, k]))
        rest = np.delete(connectivity[:, 0, 0], i, 0)
        mean = rest.mean(0)
        power = np.delete(spectra[:, 0], i, 0).mean(0)
        for model, x, y in [
            ("self", connectivity[i, 0, 0], spectra[i, 0]),
            ("population", mean, power),
            ("raw", mean, power),
            (
                "fisher",
                np.tanh(np.arctanh(np.clip(rest, -0.999999999, 0.999999999)).mean(0)),
                power,
            ),
            ("mismatch", connectivity[other[i], 0, 0], spectra[other[i], 0]),
        ]:
            off = 0 if model in ["self", "raw"] else metric(i, 0, x, y)["offset"]
            compare(all_scores.loc[sub, model], metric(i, 1, x, y, off))
        scores = {p: metric(i, 0, *xy) for p, xy in banks[0].items()}
        for model, row in cross_scores.loc[sub].iterrows():
            assert model == f"{row.grid}_{row.objective}"

            def loss(p):
                z = scores[tuple(p)]
                return dict(
                    A=-z["r"],
                    B=z["mse"],
                    C=-0.7 * z["r"] + 0.3 * z["mse"],
                    PSD=z["psd_db"],
                    fixed=0,
                )[row.objective]

            p = tuple(min(cfg["grids"][row.grid], key=loss))
            eq(row[["a", "b", "g"]], p)
            eq(
                row[["effective_a", "effective_b"]],
                np.array(p[:2]) + cfg["rate_offsets"],
            )
            compare(row, {"fit_" + k: v for k, v in scores[p].items()})
            compare(row, metric(i, 1, *banks[1][p], scores[p]["offset"]))
    for k, ms in s["reliability"].items():
        for m, z in ms.items():
            check(z, rel.xs(k, level=1)[m])
    print("All score and feature checks passed", flush=True)
    r = read("statistical_comparisons")
    ix = np.random.default_rng(cfg["bootstrap_seed"]).integers(n, size=(5000, n))
    ps = []
    for t in r.itertuples():
        x = all_scores[t.metric].unstack()
        d = np.round(
            (x[t.model] - x[t.reference]).values * (1 if t.metric == "r" else -1), 14
        )
        eq([sum(d > 0), sum(d == 0), sum(d < 0)], [t.wins, t.ties, t.losses])
        eq(
            [d.mean(), np.median(d), d.std(ddof=1), stats.iqr(d)],
            [t.mean_gain, t.median_gain, t.sd_gain, t.iqr_gain],
        )
        eq(np.quantile(d[ix].mean(1), [0.025, 0.975]), [t.lower, t.upper])
        z = d[d != 0]
        ranks = stats.rankdata(abs(z))
        w = min(ranks[z > 0].sum(), ranks[z < 0].sum())
        p = (
            2 * stats.norm.sf(abs(np.sign(z) @ ranks) / np.linalg.norm(ranks))
            if len(z)
            else 1.0
        )
        eq([w, p], [t.W, t.p])
        ps.append(p)
    o = np.argsort(ps[1:]) + 1
    eq(
        np.minimum(
            1, np.maximum.accumulate(np.array(ps)[o] * np.arange(len(o), 0, -1))
        ),
        r.p_adjusted.values[o],
    )
    for k, v in s["primary"].items():
        assert v == r.iloc[0][k] if isinstance(v, str) else np.isclose(v, r.iloc[0][k])
    for f in ["analysis.md", "summary.json", "statistical_comparisons.csv"] + [
        str(p) for p in Path("figures").glob("*.png")
    ]:
        assert Path(f).read_bytes() == (Path("share_results") / f).read_bytes()
        if f.endswith("png"):
            with Image.open(f) as im:
                assert abs(im.info["dpi"][0] - 300) < 1
                im.load()
    figures = {p.stem for p in Path("figures").glob("*.png")}
    expected = {p.stem for p in (PROJECT / "results/figures").glob("*.png")}
    assert figures and figures == set(cfg.get("figures", expected))
    if reference:
        assert figures == expected and len(figures) == 9 and len(r) == 95
    print(
        f"Verified {n} participants, {len(all_scores)} scores, {len(r)} tests and {len(figures)} figures"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check local scores against cached features."
    )
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Also check the published 102-person results",
    )
    parser.add_argument(
        "--run", type=Path, default=os.environ.get("FC", PROJECT / "runs/cohort")
    )
    args = parser.parse_args()
    if not (args.run / "experiment_config.json").is_file():
        parser.error(f"No experiment configuration in {args.run}")
    os.chdir(args.run)
    verify(args.reference)
