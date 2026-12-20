from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def q(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    return {
        "median": float(np.median(values)),
        "q1": float(np.quantile(values, 0.25)),
        "q3": float(np.quantile(values, 0.75)),
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def bootstrap_median_ci(values: np.ndarray, seed: int = 83232) -> list[float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    samples = rng.choice(values, size=(50_000, len(values)), replace=True)
    return [float(v) for v in np.quantile(np.median(samples, axis=1), [0.025, 0.975])]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recompute the extended cohort audit and its figures."
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path("."),
        help="Repository root containing results and generated PSDs",
    )
    parser.add_argument(
        "--participants",
        type=Path,
        required=True,
        help="Path to TDBRAIN_participants_V3.xlsx",
    )
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument(
        "--bank",
        type=Path,
        help="Earlier cohort bank directory containing held_out_*.npy",
    )
    args = parser.parse_args()
    project = args.project.expanduser().resolve()
    output = args.out.expanduser().resolve()
    if not args.participants.is_file():
        parser.error(f"Participant workbook not found: {args.participants}")
    bank = args.bank
    if bank is None:
        banks = [
            d
            for d in (project / "jr_fit_cohort/bank").glob("*")
            if any(d.glob("held_out_*.npy"))
        ]
        if len(banks) != 1:
            parser.error(
                "Expected one earlier cohort bank. Select its directory with --bank."
            )
        bank = banks[0]
    if not any(bank.glob("held_out_*.npy")):
        parser.error(f"No held-out spectra in {bank}")
    output.mkdir(parents=True, exist_ok=True)
    qc = pd.read_csv(project / "preprocess_cohort/cohort_qc.csv")
    fit = pd.read_csv(project / "jr_fit_cohort/subject_fits.csv")
    participants = pd.read_excel(
        args.participants,
        usecols=[
            "TDBRAIN_ID",
            "indication",
            "formal_status",
            "sessID",
            "age",
            "gender",
        ],
    )
    healthy = participants[
        pd.to_numeric(participants["sessID"], errors="coerce").eq(1)
        & participants["indication"]
        .astype("string")
        .str.strip()
        .str.upper()
        .eq("HEALTHY")
        & participants["formal_status"]
        .astype("string")
        .str.strip()
        .str.upper()
        .eq("HEALTHY")
    ].copy()
    healthy["TDBRAIN_ID"] = healthy["TDBRAIN_ID"].astype(str).str.strip().str.lower()
    cohort = qc.merge(
        healthy[["TDBRAIN_ID", "age", "gender"]],
        left_on="subject_id",
        right_on="TDBRAIN_ID",
        how="left",
        validate="one_to_one",
    )

    pass_ids = set(qc.loc[qc.status.eq("pass"), "subject_id"])
    fit_ids = set(fit["subject_id"])
    consistency = {
        "healthy_rows": int(len(healthy)),
        "qc_rows": int(len(qc)),
        "unique_qc_ids": int(qc.subject_id.nunique()),
        "fit_rows": int(len(fit)),
        "unique_fit_ids": int(fit.subject_id.nunique()),
        "pass_ids_equal_fit_ids": pass_ids == fit_ids,
        "missing_fit_ids": sorted(pass_ids - fit_ids),
        "unexpected_fit_ids": sorted(fit_ids - pass_ids),
        "nonfinite_fit_values": int(
            (~np.isfinite(fit.select_dtypes(include=[np.number]))).sum().sum()
        ),
    }

    status_counts = qc.status.value_counts().to_dict()
    status_percent = {
        key: 100 * value / len(qc) for key, value in status_counts.items()
    }
    pass_cohort = cohort[cohort.status.eq("pass")]
    excluded_cohort = cohort[cohort.status.eq("excluded_qc")]
    reason_counts = {}
    for reason in qc.reason.dropna():
        for item in str(reason).split("; "):
            reason_counts[item] = reason_counts.get(item, 0) + 1

    errors = {
        name: fit[f"{name}_held_out_rmse_db"].to_numpy(float)
        for name in ("baseline", "connected", "uncoupled")
    }
    gains = {
        "connected_vs_baseline": errors["baseline"] - errors["connected"],
        "connected_vs_uncoupled": errors["uncoupled"] - errors["connected"],
    }
    paired = {}
    for name, values in gains.items():
        reference = name.removeprefix("connected_vs_")
        wilcoxon = stats.wilcoxon(values, alternative="greater", zero_method="wilcox")
        binom = stats.binomtest(
            int(np.count_nonzero(values > 0)), len(values), 0.5, alternative="greater"
        )
        paired[name] = {
            "gain_db": q(values),
            "median_gain_95pct_bootstrap_ci": bootstrap_median_ci(values),
            "wins": int(np.count_nonzero(values > 0)),
            "losses": int(np.count_nonzero(values < 0)),
            "ties": int(np.count_nonzero(values == 0)),
            "win_rate_pct": 100 * float(np.mean(values > 0)),
            "median_relative_error_reduction_pct": float(
                np.median(values / errors[reference]) * 100
            ),
            "wilcoxon_one_sided_p": float(wilcoxon.pvalue),
            "exact_sign_test_one_sided_p": float(binom.pvalue),
            "rank_biserial": float(
                (
                    wilcoxon.statistic
                    - ((len(values) * (len(values) + 1) / 2) - wilcoxon.statistic)
                )
                / (len(values) * (len(values) + 1) / 2)
            ),
        }

    parameter_counts = {}
    for model in ("connected", "uncoupled"):
        parameter_counts[model] = {
            "drive": {
                str(k): int(v)
                for k, v in fit[f"{model}_drive"].value_counts().sort_index().items()
            },
            "b": {
                str(k): int(v)
                for k, v in fit[f"{model}_b"].value_counts().sort_index().items()
            },
            "mix": {
                str(k): int(v)
                for k, v in fit[f"{model}_mix"].value_counts().sort_index().items()
            },
            "combinations": {
                ",".join(map(str, key)): int(value)
                for key, value in fit.groupby(
                    [f"{model}_drive", f"{model}_b", f"{model}_mix"]
                )
                .size()
                .sort_values(ascending=False)
                .items()
            },
        }

    bias = {}
    for model in ("baseline", "connected", "uncoupled"):
        bias[model] = {
            "posterior_alpha_bias_db": q(
                fit[f"{model}_held_out_alpha_bias_db"].to_numpy()
            ),
            "posterior_25_35_hz_bias_db": q(
                fit[f"{model}_held_out_25_35_hz_bias_db"].to_numpy()
            ),
        }

    generalization = {}
    for model in ("baseline", "connected", "uncoupled"):
        delta = fit[f"{model}_held_out_rmse_db"] - fit[f"{model}_fit_rmse_db"]
        generalization[model] = {
            "held_out_minus_fit_rmse_db": q(delta.to_numpy()),
            "fit_held_out_spearman_rho": float(
                stats.spearmanr(
                    fit[f"{model}_fit_rmse_db"], fit[f"{model}_held_out_rmse_db"]
                ).statistic
            ),
        }

    frequencies_full = np.fft.rfftfreq(4 * 500, 1 / 500)
    band = (frequencies_full >= 2) & (frequencies_full <= 35)
    frequencies = frequencies_full[band]
    posterior_indices = [23, 24, 25]
    alpha = (frequencies >= 8) & (frequencies <= 13)
    observed_all = []
    predicted_all = {model: [] for model in ("baseline", "connected", "uncoupled")}
    shape_metrics = {
        model: {
            "flat_pearson_r": [],
            "alpha_topography_pearson_r": [],
            "posterior_alpha_peak_abs_error_hz": [],
        }
        for model in predicted_all
    }
    row_by_subject = fit.set_index("subject_id")
    for subject in fit.subject_id:
        row = row_by_subject.loc[subject]
        with np.load(
            project / f"preprocess_cohort/{subject}/pilot_spectra.npz"
        ) as spectra:
            observed = 10 * np.log10(
                np.maximum(
                    spectra["held_out_psd_uv2_per_hz"].mean(axis=0)[:, band], 1e-30
                )
            )
        observed_all.append(observed)
        observed_alpha_topography = observed[:, alpha].mean(axis=1)
        observed_posterior = observed[posterior_indices].mean(axis=0)
        observed_peak = frequencies[alpha][np.argmax(observed_posterior[alpha])]
        for model, coupled in (("baseline", 1), ("connected", 1), ("uncoupled", 0)):
            drive = int(row[f"{model}_drive"])
            rate = int(row[f"{model}_b"])
            mix = int(row[f"{model}_mix"])
            predicted = np.load(bank / f"held_out_{drive}_{rate}_{mix}_{coupled}.npy")
            predicted = predicted + float(row[f"{model}_scale_offset_db"])
            predicted_all[model].append(predicted)
            shape_metrics[model]["flat_pearson_r"].append(
                float(stats.pearsonr(observed.ravel(), predicted.ravel()).statistic)
            )
            predicted_alpha_topography = predicted[:, alpha].mean(axis=1)
            shape_metrics[model]["alpha_topography_pearson_r"].append(
                float(
                    stats.pearsonr(
                        observed_alpha_topography, predicted_alpha_topography
                    ).statistic
                )
            )
            predicted_posterior = predicted[posterior_indices].mean(axis=0)
            predicted_peak = frequencies[alpha][np.argmax(predicted_posterior[alpha])]
            shape_metrics[model]["posterior_alpha_peak_abs_error_hz"].append(
                float(abs(predicted_peak - observed_peak))
            )
    observed_all = np.stack(observed_all)
    predicted_all = {model: np.stack(values) for model, values in predicted_all.items()}
    shape_comparisons = {}
    for metric in ("flat_pearson_r", "alpha_topography_pearson_r"):
        difference = np.asarray(shape_metrics["connected"][metric]) - np.asarray(
            shape_metrics["uncoupled"][metric]
        )
        shape_comparisons[f"connected_minus_uncoupled_{metric}"] = {
            "difference": q(difference),
            "connected_better": int(np.count_nonzero(difference > 0)),
            "uncoupled_better": int(np.count_nonzero(difference < 0)),
            "wilcoxon_two_sided_p": float(stats.wilcoxon(difference).pvalue),
        }
    peak_difference = np.asarray(
        shape_metrics["uncoupled"]["posterior_alpha_peak_abs_error_hz"]
    ) - np.asarray(shape_metrics["connected"]["posterior_alpha_peak_abs_error_hz"])
    shape_comparisons["connected_peak_error_reduction_vs_uncoupled_hz"] = {
        "difference": q(peak_difference),
        "connected_better": int(np.count_nonzero(peak_difference > 0)),
        "uncoupled_better": int(np.count_nonzero(peak_difference < 0)),
        "ties": int(np.count_nonzero(peak_difference == 0)),
        "wilcoxon_two_sided_p": float(stats.wilcoxon(peak_difference).pvalue),
    }
    shape_metrics = {
        model: {metric: q(np.asarray(values)) for metric, values in metrics.items()}
        for model, metrics in shape_metrics.items()
    }

    with np.load(project / "leadfield_pilot/tdbrain_schaefer200_leadfield.npz") as lead:
        leadfield = lead["leadfield"]
        lead_info = {
            "shape": list(leadfield.shape),
            "rank": int(np.linalg.matrix_rank(leadfield)),
            "column_mean_abs_max": float(np.max(np.abs(leadfield.mean(axis=0)))),
            "spatial_order_spearman_rho": float(lead["spatial_order_check_rho"]),
            "vertices_per_parcel_min": int(lead["source_vertex_counts"].min()),
            "vertices_per_parcel_max": int(lead["source_vertex_counts"].max()),
            "montage": str(lead["montage"]),
            "head_template": str(lead["head_template"]),
            "reference": str(lead["reference"]),
        }

    count = np.loadtxt(
        project / "PyTepFit/data/Schaefer2018_200Parcels_7Networks_count.csv"
    )
    distance = np.loadtxt(
        project / "PyTepFit/data/Schaefer2018_200Parcels_7Networks_distance.csv"
    )
    connected = count > 0
    upper = np.triu(connected, 1)
    delay_ms = (distance[connected] / 2.5).astype(int)
    connectome = {
        "shape": list(count.shape),
        "symmetric_count": bool(np.allclose(count, count.T)),
        "symmetric_distance": bool(np.allclose(distance, distance.T)),
        "undirected_edges": int(np.count_nonzero(upper)),
        "density_pct": float(100 * np.count_nonzero(upper) / (200 * 199 / 2)),
        "delay_ms_min": int(delay_ms.min()),
        "delay_ms_median": float(np.median(delay_ms)),
        "delay_ms_max": int(delay_ms.max()),
    }

    results = {
        "consistency": consistency,
        "qc": {
            "status_counts": {str(k): int(v) for k, v in status_counts.items()},
            "status_percent": status_percent,
            "reason_counts": reason_counts,
            "pass_usable_seconds": q(pass_cohort.total_seconds.to_numpy()),
            "pass_fit_seconds": q(pass_cohort.fit_seconds.to_numpy()),
            "pass_held_out_seconds": q(pass_cohort.held_out_seconds.to_numpy()),
            "pass_age_years": q(pass_cohort.age.dropna().to_numpy()),
            "excluded_age_years": q(excluded_cohort.age.dropna().to_numpy()),
            "pass_gender_code_counts": {
                str(k): int(v)
                for k, v in pass_cohort.gender.value_counts(dropna=False).items()
            },
            "excluded_gender_code_counts": {
                str(k): int(v)
                for k, v in excluded_cohort.gender.value_counts(dropna=False).items()
            },
        },
        "held_out_rmse_db": {name: q(values) for name, values in errors.items()},
        "paired_comparisons": paired,
        "parameters": parameter_counts,
        "held_out_bias": bias,
        "generalization": generalization,
        "shape_metrics": shape_metrics,
        "shape_comparisons": shape_comparisons,
        "leadfield": lead_info,
        "connectome": connectome,
    }
    (output / "audit_metrics.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), layout="constrained")
    qc_labels = ["Passed", "Excluded", "Missing file"]
    qc_values = [
        status_counts.get("pass", 0),
        status_counts.get("excluded_qc", 0),
        status_counts.get("missing", 0),
    ]
    axes[0].bar(qc_labels, qc_values, color=["#2F6F8F", "#A15C38", "#7D8790"])
    axes[0].set(title="Cohort quality control", ylabel="Participants")
    axes[0].text(
        0,
        status_counts.get("pass", 0) + 3,
        f"{status_percent.get('pass', 0):.1f}%",
        ha="center",
    )
    axes[0].text(
        1,
        status_counts.get("excluded_qc", 0) + 3,
        f"{status_percent.get('excluded_qc', 0):.1f}%",
        ha="center",
    )
    axes[0].text(
        2,
        status_counts.get("missing", 0) + 3,
        f"{status_percent.get('missing', 0):.1f}%",
        ha="center",
    )

    positions = np.arange(len(fit))
    order = np.argsort(gains["connected_vs_uncoupled"])
    axes[1].axhline(0, color="0.4", lw=1)
    axes[1].plot(
        positions, gains["connected_vs_uncoupled"][order], color="#2F6F8F", lw=1.5
    )
    axes[1].fill_between(
        positions,
        0,
        gains["connected_vs_uncoupled"][order],
        where=gains["connected_vs_uncoupled"][order] >= 0,
        color="#8AB6C7",
        alpha=0.65,
    )
    axes[1].fill_between(
        positions,
        0,
        gains["connected_vs_uncoupled"][order],
        where=gains["connected_vs_uncoupled"][order] < 0,
        color="#D9A38C",
        alpha=0.65,
    )
    axes[1].set(
        title="Connected minus uncoupled comparison",
        xlabel="Participants ordered by gain",
        ylabel="RMSE reduction (dB)",
    )

    data = [errors[name] for name in ("baseline", "uncoupled", "connected")]
    bp = axes[2].boxplot(
        data,
        tick_labels=["Initial", "Uncoupled", "Connected"],
        patch_artist=True,
        showfliers=False,
    )
    for patch, color in zip(bp["boxes"], ["#B87B45", "#7D8790", "#2F6F8F"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    axes[2].set(title="Held-out spectral error", ylabel="RMSE (dB)")
    fig.savefig(output / "audit_summary.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.5), layout="constrained")
    empirical = np.median(observed_all[:, posterior_indices, :].mean(axis=1), axis=0)
    ax.axvspan(8, 13, color="0.93")
    ax.plot(frequencies, empirical, color="black", lw=2.0, label="Empirical EEG")
    colors = {"baseline": "#A15C38", "connected": "#2F6F8F", "uncoupled": "#7D8790"}
    labels = {
        "baseline": "Initial connected",
        "connected": "Fitted connected",
        "uncoupled": "Fitted uncoupled",
    }
    for model in ("baseline", "connected", "uncoupled"):
        spectrum = np.median(
            predicted_all[model][:, posterior_indices, :].mean(axis=1), axis=0
        )
        ax.plot(frequencies, spectrum, lw=1.7, color=colors[model], label=labels[model])
    ax.set(
        title="Median posterior held-out spectrum",
        xlabel="Frequency (Hz)",
        ylabel="Log PSD (dB)",
        xlim=(2, 35),
    )
    ax.legend(frameon=False)
    fig.savefig(output / "median_posterior_spectrum.png", dpi=200)
    plt.close(fig)

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
