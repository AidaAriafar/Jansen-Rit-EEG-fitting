"""Find healthy TDBRAIN eyes-closed recordings and plot one diagnostic PSD."""

import argparse
from pathlib import Path
import re

import pandas as pd

CHANNELS = (
    "Fp1 Fp2 F7 F3 Fz F4 F8 FC3 FCz FC4 T7 C3 Cz C4 T8 "
    "CP3 CPz CP4 P7 P3 Pz P4 P8 O1 Oz O2"
).split()
OCCIPITAL = ["O1", "Oz", "O2"]
RECORDING = re.compile(
    r"^(sub-[^_]+)_ses-0*1_task-restEC(?:_[^_]+)*_eeg\.bdf$", re.IGNORECASE
)


def healthy_subjects(workbook):
    columns = ["TDBRAIN_ID", "indication", "formal_status", "sessID"]
    table = pd.read_excel(workbook, usecols=columns, engine="openpyxl")
    selected = pd.to_numeric(table["sessID"], errors="coerce").eq(1)
    for column in ("indication", "formal_status"):
        selected &= table[column].astype("string").str.strip().str.upper().eq("HEALTHY")
    ids = table.loc[selected, "TDBRAIN_ID"].dropna().astype(str).str.strip().str.lower()
    return set(ids) - {""}


def plot_recording(recording, destination):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    import numpy as np
    from scipy.signal import welch

    raw = mne.io.read_raw_bdf(recording, preload=False, verbose="ERROR")
    labels = [label.strip() for label in raw.ch_names]
    lookup = dict(zip((label.lower() for label in labels), raw.ch_names))
    print(f"Channels in BDF header ({len(labels)}): {', '.join(labels)}")
    missing = [name for name in CHANNELS if name.lower() not in lookup]
    if missing:
        raise SystemExit("Expected scalp channels missing: " + ", ".join(missing))
    eeg = raw.get_data(picks=[lookup[name.lower()] for name in CHANNELS])
    fs = raw.info["sfreq"]
    window = round(4 * fs)
    if eeg.shape[1] < window or not np.isfinite(eeg).all():
        raise SystemExit(
            "EEG contains non-finite samples or is shorter than four seconds."
        )
    eeg -= eeg.mean(axis=0)
    spectra = eeg[[CHANNELS.index(name) for name in OCCIPITAL]] * 1e6
    frequencies, power = welch(spectra, fs=fs, nperseg=window, noverlap=window // 2)
    band = (frequencies >= 2) & (frequencies <= 35)

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axvspan(8, 13, color="0.9", label="Alpha band (8–13 Hz)")
    for name, channel_power in zip(OCCIPITAL, power):
        decibels = 10 * np.log10(np.maximum(channel_power[band], np.finfo(float).tiny))
        ax.plot(frequencies[band], decibels, label=name)
    ax.set(
        title="Eyes-closed EEG pilot | Average referenced, before artifact cleaning",
        xlabel="Frequency (Hz)",
        ylabel="Power spectral density (dB re 1 µV²/Hz)",
    )
    ax.legend()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
    print(f"Sampling rate: {fs:g} Hz | Duration: {eeg.shape[1] / fs:.1f} s")
    print(f"PSD plot: {destination.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Extracted TDBRAIN directory")
    parser.add_argument("participants", type=Path, help="TDBRAIN V3 Excel file")
    parser.add_argument(
        "--inventory-only", action="store_true", help="Match filenames only"
    )
    parser.add_argument("--output", type=Path, default=Path("pilot_psd.png"))
    args = parser.parse_args()
    if not args.dataset.is_dir():
        parser.error(f"Dataset directory not found: {args.dataset}")
    if not args.participants.is_file():
        parser.error(f"Participant workbook not found: {args.participants}")

    healthy = healthy_subjects(args.participants)
    matches = []
    for path in sorted(args.dataset.rglob("*_eeg.bdf")):
        match = RECORDING.fullmatch(path.name)
        if match and match[1].lower() in healthy:
            matches.append((match[1].lower(), path))
    print(f"Healthy session-1 IDs in workbook: {len(healthy)}")
    print(f"Matched eyes-closed BDF files: {len(matches)}")
    print(f"Matched unique participants: {len({subject for subject, _ in matches})}")
    if not matches:
        raise SystemExit(
            "No matches. Check whether restEC BDF files are extracted under this folder."
        )
    _, recording = matches[0]
    print(f"First matched file: {recording.relative_to(args.dataset)}")
    if not args.inventory_only:
        plot_recording(recording, args.output)


if __name__ == "__main__":
    main()
