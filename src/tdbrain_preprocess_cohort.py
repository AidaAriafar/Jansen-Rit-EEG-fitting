"""Run the existing TDBRAIN preprocessing pilot across healthy participants."""

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from tdbrain_pilot import CHANNELS, RECORDING, healthy_subjects

FIELDS = (
    "subject_id",
    "status",
    "fit_seconds",
    "held_out_seconds",
    "total_seconds",
    "fit_windows",
    "held_out_windows",
    "spectra_file",
    "reason",
)
OUTPUTS = ("pilot_spectra.npz", "qc_seconds.csv", "qc_psd.png", "raw_review.png")
MIN_TOTAL_SECONDS = 60
MIN_BLOCK_SECONDS = 20


def write_summary(root, inventory, results):
    summary = root / "cohort_qc.csv"
    temporary = summary.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for subject in sorted(inventory):
            writer.writerow(
                results.get(subject, {"subject_id": subject, "status": "pending"})
            )
    temporary.replace(summary)


def find_recordings(dataset, healthy):
    matches = {subject: [] for subject in healthy}
    for path in sorted(dataset.rglob("*_eeg.bdf")):
        match = RECORDING.fullmatch(path.name)
        if match and match[1].lower() in matches:
            matches[match[1].lower()].append(path)
    return matches


def block_info(spectra, block, fs, start, end, frequencies):
    windows = spectra[block + "_window_start_sample"]
    power = spectra[block + "_psd_uv2_per_hz"]
    if (
        windows.ndim != 1
        or not np.issubdtype(windows.dtype, np.integer)
        or power.shape != (len(windows), len(CHANNELS), len(frequencies))
        or not np.isfinite(power).all()
        or np.any(power < 0)
    ):
        raise ValueError(f"Invalid {block} window indices or spectra")
    stop = windows + 4 * fs
    if np.any(windows < start) or np.any(stop > end) or np.any(np.diff(windows) <= 0):
        raise ValueError(
            f"{block} windows are out of order or outside their time block"
        )
    if not len(windows):
        return 0.0, 0

    used_samples = 4 * fs + np.minimum(np.diff(windows), 4 * fs).sum()
    return float(used_samples / fs), len(windows)


def inspect_output(folder):
    with (folder / "qc_seconds.csv").open(newline="") as stream:
        seconds = list(csv.DictReader(stream))
    total = len(seconds)
    split = sum(row["block"] == "fit" for row in seconds)
    with np.load(folder / "pilot_spectra.npz") as spectra:
        fs = int(spectra["sampling_rate_hz"].item())
        if fs != 500 or not np.array_equal(spectra["channels"], CHANNELS):
            raise ValueError(
                "Expected the pilot's 26-channel order and a 500 Hz recording"
            )
        frequencies = spectra["frequencies_hz"]
        if not np.array_equal(frequencies, np.fft.rfftfreq(4 * fs, 1 / fs)):
            raise ValueError("Unexpected frequency grid")
        fit, n_fit = block_info(spectra, "fit", fs, 0, split * fs, frequencies)
        held, n_held = block_info(
            spectra, "held_out", fs, split * fs, total * fs, frequencies
        )
    reasons = []
    if fit + held < MIN_TOTAL_SECONDS:
        reasons.append(f"total usable time below {MIN_TOTAL_SECONDS} s")
    if fit < MIN_BLOCK_SECONDS:
        reasons.append(f"fit block below {MIN_BLOCK_SECONDS} s")
    if held < MIN_BLOCK_SECONDS:
        reasons.append(f"held-out block below {MIN_BLOCK_SECONDS} s")
    return {
        "status": "pass" if not reasons else "excluded_qc",
        "fit_seconds": fit,
        "held_out_seconds": held,
        "total_seconds": fit + held,
        "fit_windows": n_fit,
        "held_out_windows": n_held,
        "reason": "; ".join(reasons),
    }


def process(subject, recording, output, preprocess, code_hash):
    case = output / subject
    case.mkdir(exist_ok=True)
    metadata = case / "checkpoint.json"
    stat = recording.stat()
    signature = {
        "source": str(recording.resolve()),
        "size": stat.st_size,
        "modified_ns": stat.st_mtime_ns,
        "pipeline_sha256": code_hash,
    }
    if metadata.is_file() and all((case / name).is_file() for name in OUTPUTS):
        try:
            old = json.loads(metadata.read_text())
        except (OSError, ValueError):
            old = {}
        if old.get("signature") == signature and old.get("result", {}).get(
            "status"
        ) in {
            "pass",
            "excluded_qc",
        }:
            return old["result"], True

    with tempfile.TemporaryDirectory(prefix=subject + "-", dir=output) as dirname:
        staging = Path(dirname)
        completed = subprocess.run(
            [sys.executable, str(preprocess), str(recording), "--out", str(staging)],
            capture_output=True,
            text=True,
            check=False,
        )
        (case / "preprocessing.log").write_text(completed.stdout + completed.stderr)
        if completed.returncode:
            raise ValueError(
                f"Preprocessor exited with code {completed.returncode}. See preprocessing.log"
            )
        if not all((staging / name).is_file() for name in OUTPUTS):
            raise ValueError("Preprocessor did not write all expected outputs")
        result = inspect_output(staging)
        result["subject_id"] = subject
        result["spectra_file"] = f"{subject}/pilot_spectra.npz"

        if metadata.exists():
            metadata.unlink()
        for name in OUTPUTS:
            (staging / name).replace(case / name)
        (staging / metadata.name).write_text(
            json.dumps({"signature": signature, "result": result})
        )
        (staging / metadata.name).replace(metadata)
    return result, False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--participants", type=Path)
    parser.add_argument("--out", type=Path, default=Path("preprocess_cohort"))
    parser.add_argument(
        "--limit", type=int, help="Process only the first N matched IDs for a trial"
    )
    args = parser.parse_args()
    dataset = args.dataset.expanduser().resolve()
    if not dataset.is_dir() or (args.limit is not None and args.limit < 1):
        parser.error("Supply an existing dataset folder and a positive limit if used.")
    workbook = args.participants
    if workbook is None:
        filename = "TDBRAIN_participants_V3.xlsx"
        workbook = next(
            (p for p in sorted(dataset.rglob(filename)) if p.is_file()),
            Path.home() / "Downloads" / filename,
        )
    if not workbook.is_file():
        parser.error(
            "Could not locate the workbook. Pass --participants with its exact path."
        )
    script_dir = Path(__file__).resolve().parent
    preprocess = script_dir / "tdbrain_preprocess_pilot.py"
    if not preprocess.is_file():
        parser.error(
            "Place this script next to tdbrain_preprocess_pilot.py and tdbrain_pilot.py."
        )
    code_hash = hashlib.sha256(
        Path(__file__).read_bytes()
        + preprocess.read_bytes()
        + (script_dir / "tdbrain_pilot.py").read_bytes()
    ).hexdigest()

    healthy = healthy_subjects(workbook)
    inventory = find_recordings(dataset, healthy)
    jobs = []
    results = {}
    for subject, paths in inventory.items():
        if len(paths) == 1:
            jobs.append((subject, paths[0]))
        else:
            status = "missing" if not paths else "duplicate"
            reason = (
                "No matching restEC BDF"
                if not paths
                else "Multiple matching restEC BDFs"
            )
            results[subject] = {
                "subject_id": subject,
                "status": status,
                "reason": reason,
            }
    jobs.sort()
    if not jobs:
        parser.error("No healthy session-1 eyes-closed BDFs matched the workbook.")
    print(
        f"Workbook: {workbook}\nHealthy IDs: {len(healthy)} | Single matched BDF: {len(jobs)}",
        flush=True,
    )
    if args.limit is not None:
        jobs = jobs[: args.limit]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    write_summary(output, inventory, results)
    for index, (subject, recording) in enumerate(jobs, 1):
        try:
            row, reused = process(subject, recording, output, preprocess, code_hash)
        except (OSError, ValueError, KeyError) as error:
            reused = False
            row = {"subject_id": subject, "status": "error", "reason": str(error)}
        results[subject] = row
        write_summary(output, inventory, results)
        cached = " (cached)" if reused else ""
        print(f"[{index}/{len(jobs)}] {subject}: {row['status']}{cached}", flush=True)

    counts = {
        status: sum(row["status"] == status for row in results.values())
        for status in ("pass", "excluded_qc", "missing", "duplicate", "error")
    }
    print(" | ".join(f"{key}: {value}" for key, value in counts.items()))
    print(f"Pending: {len(inventory) - len(results)}")
    print(f"Summary: {output / 'cohort_qc.csv'}")


if __name__ == "__main__":
    main()
