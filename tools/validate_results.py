"""Validate internal consistency of the tracked cohort results.

This script intentionally uses only the Python standard library so it can run
quickly in CI without downloading the scientific environment or raw EEG.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parents[1]
QC = ROOT / "preprocess_cohort" / "cohort_qc.csv"
FITS = ROOT / "jr_fit_cohort" / "subject_fits.csv"
SUMMARY = ROOT / "jr_fit_cohort" / "summary.json"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Validation failed: {message}")


def finite_column(rows: list[dict[str, str]], name: str) -> list[float]:
    values = [float(row[name]) for row in rows]
    require(all(math.isfinite(value) for value in values), f"non-finite value in {name}")
    return values


def main() -> None:
    qc = read_csv(QC)
    fits = read_csv(FITS)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))

    qc_ids = [row["subject_id"] for row in qc]
    fit_ids = [row["subject_id"] for row in fits]
    pass_ids = [row["subject_id"] for row in qc if row["status"] == "pass"]

    require(len(qc) == 183, f"expected 183 QC rows, found {len(qc)}")
    require(len(qc_ids) == len(set(qc_ids)), "duplicate subject ID in QC table")
    require(len(pass_ids) == 102, f"expected 102 QC-passing IDs, found {len(pass_ids)}")
    require(len(fits) == 102, f"expected 102 fit rows, found {len(fits)}")
    require(len(fit_ids) == len(set(fit_ids)), "duplicate subject ID in fit table")
    require(set(pass_ids) == set(fit_ids), "QC-pass IDs and fitted IDs differ")
    require(summary["n_participants"] == 102, "summary participant count differs")

    for model in ("baseline", "connected", "uncoupled"):
        values = finite_column(fits, f"{model}_held_out_rmse_db")
        expected = float(summary["held_out_rmse_db"][model]["median"])
        require(math.isclose(median(values), expected, rel_tol=0, abs_tol=1e-12),
                f"{model} median does not match summary.json")

    baseline = finite_column(fits, "baseline_held_out_rmse_db")
    connected = finite_column(fits, "connected_held_out_rmse_db")
    uncoupled = finite_column(fits, "uncoupled_held_out_rmse_db")
    require(sum(c < b for c, b in zip(connected, baseline)) == 102,
            "connected-vs-baseline win count changed")
    require(sum(c < u for c, u in zip(connected, uncoupled)) == 72,
            "connected-vs-uncoupled win count changed")

    print("Validated 183 QC rows, 102 matched fits, finite metrics, and summary medians.")


if __name__ == "__main__":
    main()
