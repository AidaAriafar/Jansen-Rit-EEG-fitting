import numpy as np, pandas as pd, os, json, ast
from pathlib import Path
from scipy import stats
from PIL import Image

os.chdir(os.environ.get("FC", Path(__file__).resolve().parents[1] / "runs/cohort"))


def read(k):
    return pd.read_csv(k + ".csv")


def eq(a, b):
    np.testing.assert_allclose(
        np.asarray(a, float), np.asarray(b, float), atol=2e-11, rtol=2e-10
    )


s = json.load(open("summary.json"))
cfg = json.load(open("experiment_config.json"))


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
    for k in f.keys():
        eq(d[k], f[k])


A = read("all_scores").set_index(["subject_id", "model"]).sort_index()
X = read("cross_metric_results").set_index(["subject_id", "model"]).sort_index()
for file in [
    "cross_metric_results",
    "population_fc_baseline",
    "participant_parameters",
] + [k + "_grid_results" for k in cfg["grids"]]:
    d = read(file).set_index(["subject_id", "model"]).sort_index()
    pd.testing.assert_frame_equal(d, A.loc[d.index, d.columns], check_dtype=False)
q = read("cohort_comparison")
u = q.in_analysis
ids = sorted(q.subject_id[u])
assert len(ids) == 102 and len(A) == 1836 and len(X) == 1326 and A.index.is_unique
for name, d in A.groupby(level=1):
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
F, P, M = [np.stack([cache[i][j] for i in ids]) for j in range(3)]
rel = read("empirical_fc_reliability").set_index(["subject_id", "method"])
dur = read("usable_durations").set_index(["subject_id", "block"])
for j, ph in enumerate(["fit", "held_out"]):
    eq(dur.xs(ph, level=1).loc[ids], M[:, j])
    check(s["duration_s"][ph], M[:, j, -1])
    for k, m in enumerate(["corrected", "legacy", "plain"]):
        check(s["edges"][m][ph], F[:, j, k])
        for i, sub in enumerate(ids):
            compare(
                rel.loc[sub, m], {ph + "_" + n: x for n, x in desc(F[i, j, k]).items()}
            )


def fc(x, y):
    d = x - y
    return dict(
        r=np.dot(x - x.mean(), y - y.mean())
        / np.linalg.norm(x - x.mean())
        / np.linalg.norm(y - y.mean()),
        mae=np.mean(abs(d)),
        rmse=np.linalg.norm(d) / np.sqrt(325),
        mse=np.mean(d * d),
    )


def metric(i, j, x, y, off=None):
    z = 10 * np.log10(P[i, j] / y)
    if off is None:
        off = z.mean()
    return dict(
        **fc(F[i, j, 0], x), offset=off, psd_db=np.sqrt(np.mean((z - off) ** 2))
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
perm = np.random.default_rng(907).permutation(102)
other = dict(zip(perm, np.roll(perm, 1)))
for i, sub in enumerate(ids):
    for k, m in enumerate(["corrected", "legacy", "plain"]):
        compare(rel.loc[sub, m], fc(*F[i, :, k]))
    rest = np.delete(F[:, 0, 0], i, 0)
    mean = rest.mean(0)
    power = np.delete(P[:, 0], i, 0).mean(0)
    for model, x, y in [
        ("self", F[i, 0, 0], P[i, 0]),
        ("population", mean, power),
        ("raw", mean, power),
        ("fisher", np.tanh(np.arctanh(rest).mean(0)), power),
        ("mismatch", F[other[i], 0, 0], P[other[i], 0]),
    ]:
        off = 0 if model in ["self", "raw"] else metric(i, 0, x, y)["offset"]
        compare(A.loc[sub, model], metric(i, 1, x, y, off))
    scores = {p: metric(i, 0, *xy) for p, xy in banks[0].items()}
    for model, row in X.loc[sub].iterrows():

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
        eq(row[["effective_a", "effective_b"]], np.array(p[:2]) + 1)
        compare(row, {"fit_" + k: v for k, v in scores[p].items()})
        compare(row, metric(i, 1, *banks[1][p], scores[p]["offset"]))
for k, ms in s["reliability"].items():
    for m, z in ms.items():
        check(z, rel.xs(k, level=1)[m])
print("All score and feature checks passed", flush=True)
r = read("statistical_comparisons")
ix = np.random.default_rng(651).integers(102, size=(5000, 102))
ps = []
for t in r.itertuples():
    x = A[t.metric].unstack()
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
    np.minimum(1, np.maximum.accumulate(np.array(ps)[o] * np.arange(len(o), 0, -1))),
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
assert len(list(Path("figures").glob("*.png"))) == 9
print("Verified", len(r), "tests and nine figures")
print(
    r[(r.model == "original_C") & (r.reference == "uncoupled_C")][
        ["metric", "p_adjusted"]
    ]
)
