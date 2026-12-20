"""Pilot fit of two resting Jansen–Rit parameters to TDBRAIN EEG spectra.

Numerical dynamics adapted from tdbrain_jr_smoke.py and PyTepFit 66b94e4.
The original baseline is mean drive 0 and inhibitory rate parameter 50 s^-1
(actual decay rate 51 s^-1 owing to the upstream lower bound).
"""

import argparse
import csv
from itertools import product
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt, welch
from scipy.special import expit

BASELINE = (0, 50)
SEARCH_SEED = 42
EVALUATION_SEED = 94
FS = 500
BURN = 2


def load_matrix(repo, suffix):
    file = repo / "data" / f"Schaefer2018_200Parcels_7Networks_{suffix}.csv"
    data = np.loadtxt(file)
    if (
        data.shape != (200, 200)
        or not np.isfinite(data).all()
        or np.any(data < 0)
        or not np.allclose(data, data.T)
        or not np.allclose(np.diag(data), 0)
    ):
        raise ValueError(f"Expected a finite, symmetric 200 × 200 matrix: {file}")
    return data


def simulate(count, distance, seconds, burn, seed, mean_drive, inhibitory_rate):
    dt, fs, substeps = 0.0001, 1000, 10
    rng = np.random.default_rng(seed)
    weights = np.log1p(count)
    weights /= np.linalg.norm(weights)
    target, source = np.nonzero(weights)
    edge_weights = weights[target, source]
    degree = weights.sum(axis=1)

    delays = (distance[source, target] / 2.5).astype(int)
    history = np.zeros((int(delays.max()) + 1, count.shape[0]))
    m, e, i, dm, de, di = np.zeros((6, count.shape[0]))
    output = np.empty((count.shape[0], seconds * fs))
    noise_scale = 250
    gain = 1000.01
    inhibitory_decay = 1 + inhibitory_rate

    for sample in range((seconds + burn) * fs):
        for drive in rng.standard_normal((substeps, count.shape[0])):
            delayed_e = np.bincount(
                target,
                edge_weights * history[delays, source],
                minlength=count.shape[0],
            )
            firing_m = 5 * expit(0.56 * (e - i - 6))
            firing_e = (
                mean_drive
                + noise_scale * drive
                + gain * (delayed_e - degree * e)
                + 108.01 * 5 * expit(0.56 * (135.01 * m - 6))
            )
            firing_i = 33.76 * 5 * expit(0.56 * (33.76 * m - 6))
            next_dm = dm + dt * (
                3.25 * 101 * 500 * np.tanh(firing_m / 500) - 202 * dm - 101**2 * m
            )
            next_de = de + dt * (
                3.25 * 101 * 500 * np.tanh(firing_e / 500) - 202 * de - 101**2 * e
            )
            next_di = di + dt * (
                22 * inhibitory_decay * 500 * np.tanh(firing_i / 500)
                - 2 * inhibitory_decay * di
                - inhibitory_decay**2 * i
            )
            m, e, i = m + dt * dm, e + dt * de, i + dt * di
            dm, de, di = next_dm, next_de, next_di
            history[0] = e
        history[1:] = history[:-1].copy()
        if sample >= burn * fs:
            output[:, sample - burn * fs] = e - i
    return output, fs, len(edge_weights), int(delays.max())


def as_db(power):
    return 10 * np.log10(np.maximum(power, 1e-30))


def model_spectrum(count, distance, leadfield, seconds, seed, params, frequencies):
    sources, source_fs, _, _ = simulate(count, distance, seconds, BURN, seed, *params)
    if source_fs != 2 * FS or not np.isfinite(sources).all():
        raise ValueError(
            "Simulation produced an unexpected rate or non-finite samples."
        )
    eeg = resample_poly(leadfield @ sources, 1, 2, axis=-1)
    sos = butter(4, [1, 40], btype="bandpass", fs=FS, output="sos")
    eeg = sosfiltfilt(sos, eeg, axis=-1)[:, FS:-FS]
    freq, power = welch(eeg, fs=FS, nperseg=4 * FS, noverlap=2 * FS)
    if freq.shape != frequencies.shape or not np.allclose(freq, frequencies):
        raise ValueError("Simulated and empirical frequency grids differ.")
    band = (freq >= 2) & (freq <= 35)
    return as_db(power[:, band])


def rmse(observed, model):
    return float(np.sqrt(np.mean((observed - model) ** 2)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("PyTepFit"))
    parser.add_argument(
        "--spectra", type=Path, default=Path("preprocess_pilot/pilot_spectra.npz")
    )
    parser.add_argument(
        "--lead",
        type=Path,
        default=Path("leadfield_pilot/tdbrain_schaefer200_leadfield.npz"),
    )
    parser.add_argument("--out", type=Path, default=Path("jr_fit_pilot"))
    parser.add_argument("--search-seconds", type=int, default=14)
    parser.add_argument("--evaluation-seconds", type=int, default=26)
    parser.add_argument("--drives", type=int, nargs="+", default=[0, 120, 220])
    parser.add_argument("--rates", type=int, nargs="+", default=[40, 50, 60])
    args = parser.parse_args()
    if min(args.search_seconds, args.evaluation_seconds) < 6:
        parser.error("Use at least six seconds per simulation for filtering and Welch.")
    if min(args.rates) <= 0 or min(args.drives) < 0:
        parser.error("Inhibitory rates must be positive and mean drive non-negative.")

    count, distance = [
        load_matrix(args.repo, suffix) for suffix in ("count", "distance")
    ]
    if not count.any() or np.any((count > 0) & (distance <= 0)):
        parser.error("Connected edges must have positive pathway lengths.")

    with np.load(args.lead) as data:
        leadfield = data["leadfield"]
        lead_channels = data["channels"]
    with np.load(args.spectra) as data:
        channels = data["channels"].tolist()
        frequencies = data["frequencies_hz"]
        fit_windows = data["fit_psd_uv2_per_hz"]
    if (
        len(channels) != 26
        or not np.array_equal(lead_channels, channels)
        or leadfield.shape != (26, 200)
        or not np.isfinite(leadfield).all()
        or not np.allclose(leadfield.mean(axis=0), 0, atol=1e-10)
    ):
        parser.error(
            "Expected a finite 26 × 200 average-referenced lead field in EEG channel order."
        )
    if not len(fit_windows) or not np.isfinite(fit_windows).all():
        parser.error("No finite fit-window PSDs.")
    band = (frequencies >= 2) & (frequencies <= 35)
    observed_fit = as_db(fit_windows.mean(axis=0)[:, band])

    args.out.mkdir(parents=True, exist_ok=True)
    candidates = list(dict.fromkeys([BASELINE, *product(args.drives, args.rates)]))
    scores = {}
    with (args.out / "search.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["mean_drive", "inhibitory_rate_parameter", "offset_db", "fit_rmse_db"]
        )
        for idx, params in enumerate(candidates, start=1):
            print(
                f"[{idx}/{len(candidates)}] drive={params[0]}  b={params[1]}",
                flush=True,
            )
            predicted = model_spectrum(
                count,
                distance,
                leadfield,
                args.search_seconds,
                SEARCH_SEED,
                params,
                frequencies,
            )
            offset = float((observed_fit - predicted).mean())
            score = rmse(observed_fit, predicted + offset)
            scores[params] = score, offset
            writer.writerow([*params, offset, score])
            stream.flush()
            print(f"  Fit RMSE: {score:.2f} dB", flush=True)

    best = min(candidates, key=lambda params: scores[params][0])
    print(f"Selected using fit block: drive={best[0]}  b={best[1]}", flush=True)
    with np.load(args.spectra) as data:
        held_windows = data["held_out_psd_uv2_per_hz"]
    if not len(held_windows) or not np.isfinite(held_windows).all():
        parser.error("No finite held-out-window PSDs.")
    observed_held = as_db(held_windows.mean(axis=0)[:, band])

    evaluation = {}
    for params in dict.fromkeys((BASELINE, best)):
        print(
            f"Evaluating with a fresh seed: drive={params[0]}  b={params[1]}",
            flush=True,
        )
        prediction = (
            model_spectrum(
                count,
                distance,
                leadfield,
                args.evaluation_seconds,
                EVALUATION_SEED,
                params,
                frequencies,
            )
            + scores[params][1]
        )
        evaluation[params] = prediction
    baseline_held = rmse(observed_held, evaluation[BASELINE])
    fitted_held = rmse(observed_held, evaluation[best])
    summary = {
        "search_seed": SEARCH_SEED,
        "evaluation_seed": EVALUATION_SEED,
        "search_seconds": args.search_seconds,
        "evaluation_seconds": args.evaluation_seconds,
        "baseline_parameters": BASELINE,
        "selected_parameters": best,
        "baseline_fit_rmse_db": scores[BASELINE][0],
        "selected_fit_rmse_db": scores[best][0],
        "baseline_held_out_rmse_db": baseline_held,
        "selected_held_out_rmse_db": fitted_held,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True, layout="constrained")
    for ax, channel in zip(axes, ("O1", "Oz", "O2")):
        index = channels.index(channel)
        f = frequencies[band]
        ax.axvspan(8, 13, color="0.92")
        ax.plot(f, observed_held[index], color="black", label="Held-out EEG")
        ax.plot(f, evaluation[BASELINE][index], color="tab:orange", label="Baseline")
        ax.plot(f, evaluation[best][index], color="tab:blue", label="Selected model")
        ax.set(title=channel, xlabel="Frequency (Hz)")
    axes[0].set_ylabel("PSD (dB, model scale aligned using fit data)")
    axes[0].legend()
    fig.savefig(args.out / "held_out_psd.png", dpi=150)
    plt.close(fig)

    print(f"Fit RMSE: {scores[BASELINE][0]:.2f} → {scores[best][0]:.2f} dB")
    print(f"Held-out RMSE: {baseline_held:.2f} → {fitted_held:.2f} dB")
    print(f"Reports: {args.out.resolve()}")


if __name__ == "__main__":
    main()
