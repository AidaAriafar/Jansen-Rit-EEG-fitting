"""Compare fitted JR models to a leave-one-participant-out mean PSD baseline."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = ("baseline", "connected", "uncoupled")
RMSE_COLUMNS = {name: f"{name}_held_out_rmse_db" for name in MODELS}
ALIGNED = "population_aligned_held_out_rmse_db"
RAW = "population_raw_held_out_rmse_db"
FLOOR = 1e-30


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def load_spectra(path, expected):
    with np.load(path, allow_pickle=False) as data:
        channels = data["channels"]
        freq = data["frequencies_hz"]
        if (
            channels.shape != (26,)
            or len(set(channels)) != 26
            or freq.ndim != 1
            or not np.isfinite(freq).all()
            or not np.isclose(data["sampling_rate_hz"].item(), 500)
            or not np.array_equal(freq, np.fft.rfftfreq(2000, 1 / 500))
        ):
            raise ValueError(f"Unexpected EEG channels or frequency grid in {path}")
        if expected is not None and not np.array_equal(channels, expected):
            raise ValueError(f"Channel order differs in {path}")
        band = (freq >= 2) & (freq <= 35)
        psds = []
        for block in ("fit", "held_out"):
            power = data[f"{block}_psd_uv2_per_hz"]
            if (
                power.ndim != 3
                or power.shape[0] == 0
                or power.shape[1:] != (26, len(freq))
                or not np.isfinite(power).all()
                or (power < 0).any()
            ):
                raise ValueError(f"Invalid {block} PSD in {path}")
            psds.append(power[:, :, band].mean(axis=0, dtype=np.float64))
    return channels, *psds


def describe(values):
    low, med, high = np.quantile(values, [0.25, 0.5, 0.75])
    return {"median": float(med), "q1": float(low), "q3": float(high)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qc", type=Path, default=Path("preprocess_cohort/cohort_qc.csv")
    )
    parser.add_argument(
        "--fits", type=Path, default=Path("jr_fit_cohort/subject_fits.csv")
    )
    parser.add_argument("--out", type=Path, default=Path("jr_population_baseline"))
    args = parser.parse_args()

    passed = [row for row in read_rows(args.qc) if row["status"] == "pass"]
    fit_rows = read_rows(args.fits)
    fit_index = {row["subject_id"]: row for row in fit_rows}
    subjects = [row["subject_id"] for row in passed]
    if (
        len(subjects) < 2
        or len(set(subjects)) != len(subjects)
        or len(fit_index) != len(fit_rows)
        or set(subjects) != set(fit_index)
    ):
        parser.error(
            "Expected at least two unique QC-pass IDs and exactly matching fit rows."
        )
    channels = None
    fitted, held = [], []
    for row in passed:
        channels, fit, test = load_spectra(
            args.qc.parent / row["spectra_file"], channels
        )
        fitted.append(fit)
        held.append(test)
    fitted = np.stack(fitted)
    held_db = 10 * np.log10(np.maximum(np.stack(held), FLOOR))

    population = (fitted.sum(axis=0, keepdims=True) - fitted) / (len(subjects) - 1)
    population_db = 10 * np.log10(np.maximum(population, FLOOR))
    target_fit_db = 10 * np.log10(np.maximum(fitted, FLOOR))
    offsets = (target_fit_db - population_db).mean(axis=(1, 2))
    raw_error = np.sqrt(np.mean((held_db - population_db) ** 2, axis=(1, 2)))
    aligned_error = np.sqrt(
        np.mean((held_db - population_db - offsets[:, None, None]) ** 2, axis=(1, 2))
    )
    errors = {
        name: np.array([float(fit_index[s][col]) for s in subjects])
        for name, col in RMSE_COLUMNS.items()
    }
    if any(not np.isfinite(v).all() or (v < 0).any() for v in errors.values()):
        parser.error("Fit results contain invalid RMSE values.")

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "population_baseline_by_subject.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "subject_id",
                "population_scale_offset_db",
                ALIGNED,
                RAW,
                *RMSE_COLUMNS.values(),
                "population_aligned_minus_connected_db",
                "population_raw_minus_connected_db",
            ]
        )
        for i, subject in enumerate(subjects):
            writer.writerow(
                [
                    subject,
                    offsets[i],
                    aligned_error[i],
                    raw_error[i],
                    *(errors[name][i] for name in MODELS),
                    aligned_error[i] - errors["connected"][i],
                    raw_error[i] - errors["connected"][i],
                ]
            )
    summary = {
        "n_participants": len(subjects),
        "n_other_people_per_baseline": len(subjects) - 1,
        "frequency_band_hz": [2, 35],
        "n_channels": 26,
        "held_out_rmse_db": {
            name: describe(values)
            for name, values in {
                **errors,
                "population_aligned": aligned_error,
                "population_raw": raw_error,
            }.items()
        },
        "paired_connected_vs_population": {},
    }
    for name, reference in (("aligned", aligned_error), ("raw", raw_error)):
        gain = reference - errors["connected"]
        summary["paired_connected_vs_population"][name] = {
            "gain_db": describe(gain),
            "connected_lower_error": int((gain > 0).sum()),
            "population_lower_error": int((gain < 0).sum()),
            "ties": int((gain == 0).sum()),
        }
    report = json.dumps(summary, indent=2) + "\n"
    (args.out / "summary.json").write_text(report, encoding="utf-8")
    print(report, end="")
    print(f"Reports: {args.out.resolve()}")


if __name__ == "__main__":
    main()
