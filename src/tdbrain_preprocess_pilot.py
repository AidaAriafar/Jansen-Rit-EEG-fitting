"""Screen one TDBRAIN restEC BDF and export a provisional EEG preprocessing report."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

from tdbrain_pilot import CHANNELS, OCCIPITAL


def clean_block(eeg, flagged, fs, filt):
    """Filter clean runs independently and trim one second at their edges."""
    transitions = np.flatnonzero(np.diff(np.r_[False, ~flagged, False]))
    n_window = 4 * fs
    chunks, starts, kept = [], [], []
    for first, last in zip(transitions[::2], transitions[1::2]):
        start = first * fs
        stop = min(last * fs, eeg.shape[1])
        if stop - start < n_window + 2 * fs:
            continue
        filtered = sosfiltfilt(filt, eeg[:, start:stop], axis=-1)
        filtered -= filtered.mean(axis=0)
        first_start = start + fs
        last_stop = stop - fs
        for pos in range(first_start, last_stop - n_window + 1, 2 * fs):
            local_start = pos - start
            chunks.append(filtered[:, local_start : local_start + n_window])
            starts.append(pos)
        kept.append((first_start, starts[-1] + n_window))
    spectra = np.empty((0, len(CHANNELS), n_window // 2 + 1))
    if chunks:
        _, spectra = welch(np.stack(chunks), fs=fs, nperseg=n_window, axis=-1)
    return spectra, np.asarray(starts, dtype=int), kept


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bdf", type=Path)
    parser.add_argument("--out", type=Path, default=Path("preprocess_pilot"))
    parser.add_argument("--peak-to-peak-uv", type=float, default=150.0)
    parser.add_argument("--flat-uv", type=float, default=0.5)
    args = parser.parse_args()
    if not 0 < args.flat_uv < args.peak_to_peak_uv:
        parser.error("Use thresholds with 0 < flat-uv < peak-to-peak-uv.")

    raw = mne.io.read_raw_bdf(args.bdf, preload=False, verbose="ERROR")
    fs = int(raw.info["sfreq"])
    if raw.info["sfreq"] != fs or fs <= 80:
        parser.error("This pilot expects an integer sampling rate above 80 Hz.")
    names = {name.strip().lower(): name for name in raw.ch_names}
    missing = [name for name in CHANNELS if name.lower() not in names]
    if missing:
        parser.error("Missing scalp channels: " + ", ".join(missing))

    scalp = raw.get_data(picks=[names[name.lower()] for name in CHANNELS]) * 1e6
    seconds = scalp.shape[1] // fs
    if seconds < 15:
        parser.error("Recording is too short for separate fit and evaluation blocks.")

    scalp = scalp[:, : seconds * fs]
    data = scalp.reshape(len(CHANNELS), seconds, fs)
    finite = np.isfinite(data).all(axis=-1)
    ranges = np.ptp(np.where(np.isfinite(data), data, 0), axis=-1)
    large = finite & (ranges > args.peak_to_peak_uv)
    flat = finite & (ranges < args.flat_uv)
    flagged = (large | flat | ~finite).any(axis=0)

    excluded = np.convolve(flagged, np.ones(3, dtype=int), mode="same") > 0
    split = int(0.6 * seconds)
    filt = butter(4, [1, 40], fs=fs, btype="bandpass", output="sos")
    fit, fit_starts, fit_kept = clean_block(
        scalp[:, : split * fs], excluded[:split], fs, filt
    )
    hold, hold_starts, hold_kept = clean_block(
        scalp[:, split * fs :], excluded[split:], fs, filt
    )
    hold_starts += split * fs
    hold_kept = [(start + split * fs, stop + split * fs) for start, stop in hold_kept]
    fit_sec = sum(stop - start for start, stop in fit_kept) / fs
    hold_sec = sum(stop - start for start, stop in hold_kept) / fs

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "qc_seconds.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "second",
                "block",
                "large_channels",
                "flat_channels",
                "nonfinite_channels",
                "excluded_with_margin",
            ]
        )
        for sec in range(seconds):
            labels = [
                " ".join(np.asarray(CHANNELS)[mask[:, sec]])
                for mask in (large, flat, ~finite)
            ]
            writer.writerow(
                [
                    sec,
                    "fit" if sec < split else "held_out",
                    *labels,
                    bool(excluded[sec]),
                ]
            )

    freq = np.fft.rfftfreq(4 * fs, 1 / fs)
    np.savez_compressed(
        args.out / "pilot_spectra.npz",
        channels=CHANNELS,
        frequencies_hz=freq,
        sampling_rate_hz=fs,
        fit_psd_uv2_per_hz=fit,
        fit_window_start_sample=fit_starts,
        held_out_psd_uv2_per_hz=hold,
        held_out_window_start_sample=hold_starts,
    )

    fig, (timeline, fit_ax, hold_ax) = plt.subplots(
        3,
        1,
        figsize=(9, 8),
        layout="constrained",
        gridspec_kw={"height_ratios": [0.55, 1, 1]},
    )
    timeline.broken_barh(
        [(int(sec), 1) for sec in np.flatnonzero(excluded)],
        (0.62, 0.28),
        facecolors="tab:red",
    )
    for kept, color in ((fit_kept, "tab:blue"), (hold_kept, "tab:green")):
        timeline.broken_barh(
            [(a / fs, (b - a) / fs) for a, b in kept], (0.12, 0.28), facecolors=color
        )
    timeline.axvline(split, color="black", linestyle="--")
    timeline.set(
        xlim=(0, seconds),
        ylim=(0, 1),
        xlabel="Recording time (s)",
        yticks=[0.26, 0.76],
        yticklabels=["Used", "Excluded"],
    )
    timeline.set_title("Artifact screening and time split")
    band = (freq >= 2) & (freq <= 35)
    for ax, psds, title in (
        (fit_ax, fit, "Fit block"),
        (hold_ax, hold, "Held-out block"),
    ):
        ax.axvspan(8, 13, color="0.92")
        if len(psds):
            mean_power = psds.mean(axis=0)
            for name in OCCIPITAL:
                power = mean_power[CHANNELS.index(name), band]
                ax.plot(freq[band], 10 * np.log10(np.maximum(power, 1e-30)), label=name)
            ax.legend()
        else:
            ax.text(
                0.5,
                0.5,
                "No usable four-second windows",
                ha="center",
                transform=ax.transAxes,
            )
        ax.set(
            title=title,
            xlim=(2, 35),
            xlabel="Frequency (Hz)",
            ylabel="PSD (dB re 1 µV²/Hz)",
        )
    fig.savefig(args.out / "qc_psd.png", dpi=150)
    plt.close(fig)

    preview = [
        name
        for name in ("Fp1", "Oz", "VPVA", "VNVB", "HPHL", "HNHR")
        if name.lower() in names
    ]
    traces = raw.get_data(picks=[names[name.lower()] for name in preview]) * 1e6
    fig, axes = plt.subplots(
        len(preview), 1, sharex=True, figsize=(12, 8), layout="constrained"
    )
    time = np.arange(traces.shape[1]) / fs
    for ax, label, trace in zip(axes, preview, traces):
        ax.plot(time, trace, linewidth=0.45)
        ax.set_ylabel(label + " (µV)")
    axes[0].set_title("Unfiltered EEG and eye channels | visual review")
    axes[-1].set_xlabel("Recording time (s)")
    fig.savefig(args.out / "raw_review.png", dpi=150)
    plt.close(fig)

    counts = (large | flat | ~finite).sum(axis=1)
    most_flagged = np.argsort(-counts)[:3]
    print(f"Recording: {seconds} s at {fs} Hz | 26 scalp channels")
    print(f"Flagged: {flagged.sum()} s | with margins: {excluded.sum()} s")
    print(
        "Most often flagged: "
        + ", ".join(
            f"{CHANNELS[i]} ({counts[i]} s)" for i in most_flagged if counts[i]
        ).strip(", ")
        if flagged.any()
        else "No channels flagged by the amplitude screen."
    )
    print(f"Fit: {fit_sec:g} usable s, {len(fit)} windows")
    print(f"Held-out: {hold_sec:g} usable s, {len(hold)} windows")
    print(f"Review plots and CSV in: {args.out.resolve()}")
    if fit_sec + hold_sec < 60 or min(fit_sec, hold_sec) < 20:
        print(
            "Below the provisional pilot target of 60 usable seconds total "
            "and at least 20 seconds in each block."
        )


if __name__ == "__main__":
    main()
