"""Run a source-space resting Jansen–Rit smoke test using PyTepFit matrices.

The dynamics follow RNNJANSEN at PyTepFit commit 66b94e4, with fixed weights,
no TMS input, nominal notebook parameters, and zero initial states. This
NumPy implementation retains the upstream 0.1 ms Euler step and 1 ms
delay-buffer update. It does not project to electrodes or fit EEG.
Reference: https://github.com/GriffithsLab/PyTepFit
"""

import argparse
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import welch
from scipy.special import expit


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


def simulate(count, distance, seconds, burn, seed):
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

    for sample in range((seconds + burn) * fs):
        for drive in rng.standard_normal((substeps, count.shape[0])):
            delayed_e = np.bincount(
                target,
                edge_weights * history[delays, source],
                minlength=count.shape[0],
            )
            firing_m = 5 * expit(0.56 * (e - i - 6))
            firing_e = (
                noise_scale * drive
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
                22 * 51 * 500 * np.tanh(firing_i / 500) - 102 * di - 51**2 * i
            )
            m, e, i = m + dt * dm, e + dt * de, i + dt * di
            dm, de, di = next_dm, next_de, next_di
            history[0] = e
        history[1:] = history[:-1].copy()
        if sample >= burn * fs:
            output[:, sample - burn * fs] = e - i
    return output, fs, len(edge_weights), int(delays.max())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("PyTepFit"))
    parser.add_argument("--out", type=Path, default=Path("jr_smoke"))
    parser.add_argument("--seconds", type=int, default=8)
    parser.add_argument("--burn", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.seconds < 4 or args.burn < 1:
        parser.error("Use at least four recorded seconds and one burn-in second.")

    count = load_matrix(args.repo, "count")
    distance = load_matrix(args.repo, "distance")
    if not count.any() or np.any((count > 0) & (distance <= 0)):
        parser.error("Connection weights require positive pathway lengths.")

    print(
        f"Simulating {args.burn} s burn-in + {args.seconds} s of source signals.",
        flush=True,
    )
    start = perf_counter()
    sources, fs, edges, max_delay = simulate(
        count, distance, args.seconds, args.burn, args.seed
    )
    elapsed = perf_counter() - start
    if not np.isfinite(sources).all() or np.any(np.std(sources, axis=1) == 0):
        raise SystemExit("Simulation produced non-finite values or a constant parcel.")

    freq, psd = welch(sources, fs=fs, nperseg=4 * fs, noverlap=2 * fs, axis=-1)
    band = (freq >= 2) & (freq <= 35)
    average = psd.mean(axis=0)
    peak = freq[band][average[band].argmax()]
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out / "jr_sources.npz",
        sources=sources,
        sampling_rate_hz=fs,
        frequencies_hz=freq,
        parcel_psd=psd,
        seed=args.seed,
    )
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.semilogy(freq[band], average[band])
    ax.set(
        xlabel="Frequency (Hz)",
        ylabel="Power (model units²/Hz)",
        title="Resting Jansen–Rit | Mean PSD across cortical sources",
    )
    fig.savefig(args.out / "jr_source_psd.png", dpi=150)
    plt.close(fig)

    print(f"Parcels: {count.shape[0]} | Directed matrix entries: {edges}")
    print(f"Maximum delay on connected edges: {max_delay} ms")
    print(f"Source array: {sources.shape} at {fs} Hz | All values finite")
    print(f"Strongest mean source-PSD bin from 2–35 Hz: {peak:g} Hz")
    print(f"CPU simulation time: {elapsed:.1f} s")
    print(f"Outputs: {args.out.resolve()}")


if __name__ == "__main__":
    main()
