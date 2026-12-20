"""Fit the resting Jansen–Rit model to all QC-passing TDBRAIN recordings.

Uses the PyTepFit 66b94e4 dynamics from the project pilot, with a bounded
search over three parameters and an independently fitted uncoupled control.
"""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, lfilter, resample_poly, sosfiltfilt, welch
from scipy.special import expit

FS = 500
BURN = 2
BASELINE = (0, 50, 0, True)
GRID = tuple(product((220, 240), (40, 50), (0, 5, 10)))
FIT = ("fit", 14, (42, 43, 44))
EVAL = ("held_out", 26, (101, 102, 103))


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


def simulate(
    count, distance, seconds, burn, seed, mean_drive, inhibitory_rate, mix, coupled
):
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
    gain = 1000.01 if coupled else 0.0
    inhibitory_decay = 1 + inhibitory_rate

    if np.any(delays == 0):
        raise ValueError("Expected positive delays on all connected edges.")
    rho = np.exp(-2 * np.pi * 10 * dt)
    innovation = 1 - rho
    normalization = np.sqrt(1 + 2 * mix * innovation + mix**2 * innovation / (1 + rho))
    filter_state = np.zeros((1, count.shape[0]))
    for sample in range((seconds + burn) * fs):
        white = rng.standard_normal((substeps, count.shape[0]))
        if mix:
            low, filter_state = lfilter(
                [innovation], [1, -rho], white, axis=0, zi=filter_state
            )
            white = (white + mix * low) / normalization
        delayed_e = (
            np.bincount(
                target, edge_weights * history[delays, source], minlength=count.shape[0]
            )
            if coupled
            else 0.0
        )
        for drive in white:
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


def load_targets(qc_path, channels):
    with qc_path.open(newline="") as stream:
        passed = [row for row in csv.DictReader(stream) if row["status"] == "pass"]
    if not passed:
        raise ValueError("The QC file contains no pass rows.")
    if len({row["subject_id"] for row in passed}) != len(passed):
        raise ValueError("Duplicate subject ID in the pass rows.")

    frequencies = np.fft.rfftfreq(4 * FS, 1 / FS)
    band = (frequencies >= 2) & (frequencies <= 35)
    targets = []
    for row in passed:
        path = qc_path.parent / row["spectra_file"]
        try:
            with np.load(path) as data:
                if (
                    not np.array_equal(data["channels"], channels)
                    or not np.isclose(data["sampling_rate_hz"].item(), FS)
                    or not np.array_equal(data["frequencies_hz"], frequencies)
                ):
                    raise ValueError(
                        "Channel order, sample rate or frequency grid mismatch"
                    )
                averages = []
                for block in (FIT[0], EVAL[0]):
                    power = data[block + "_psd_uv2_per_hz"]
                    if (
                        power.ndim != 3
                        or power.shape[0] == 0
                        or power.shape[1:] != (len(channels), len(frequencies))
                        or not np.isfinite(power).all()
                        or np.any(power < 0)
                    ):
                        raise ValueError(f"Malformed {block} PSD")
                    averages.append(as_db(power.mean(axis=0)[:, band]))
        except (ValueError, KeyError, OSError) as error:
            raise ValueError(f"{row['subject_id']} ({path}): {error}") from error
        targets.append((row["subject_id"], *averages))
    return targets, frequencies


def cache_folder(output, inputs):
    checksum = hashlib.sha256(Path(__file__).read_bytes())
    for item in inputs:
        checksum.update(item.read_bytes())
    cache = output / "bank" / checksum.hexdigest()[:20]
    cache.mkdir(parents=True, exist_ok=True)
    return cache


def initialize_worker(inputs, cache):
    global worker_inputs, worker_cache
    worker_inputs, worker_cache = inputs, cache


def cached_spectrum(job):
    params, phase = job
    drive, rate, mix, coupled = params
    name, seconds, seeds = phase
    path = worker_cache / f"{name}_{drive}_{rate}_{mix}_{int(coupled)}.npy"
    if path.exists():
        try:
            array = np.load(path)
            if array.shape == (26, 133) and np.isfinite(array).all():
                return params, array
        except (ValueError, OSError, EOFError):
            pass

    count, distance, leadfield, frequencies = worker_inputs
    powers = []
    for seed in seeds:
        db = model_spectrum(
            count, distance, leadfield, seconds, seed, params, frequencies
        )
        if not np.isfinite(db).all():
            raise ValueError(f"Non-finite simulated spectrum for {params}")
        powers.append(10 ** (db / 10))
    spectrum = as_db(np.mean(powers, axis=0))
    with NamedTemporaryFile(dir=worker_cache, suffix=".npy", delete=False) as stream:
        np.save(stream, spectrum)
        temporary = Path(stream.name)
    temporary.replace(path)
    print(
        f"  {name}: drive={drive}, b={rate}, mix={mix}, coupled={coupled}", flush=True
    )
    return params, spectrum


def bank_for(pool, candidates, phase):
    print(f"{phase[0]} bank: {len(candidates)} parameter sets.", flush=True)
    return dict(pool.map(cached_spectrum, ((params, phase) for params in candidates)))


def align_and_score(observed, predicted):
    offset = float((observed - predicted).mean())
    return float(np.sqrt(np.mean((observed - predicted - offset) ** 2))), offset


def select_parameters(targets, fit_bank):
    selected = []
    for subject, fit_target, held_target in targets:
        scores = {
            params: align_and_score(fit_target, prediction)
            for params, prediction in fit_bank.items()
        }
        connected = min(
            (params for params in scores if params != BASELINE and params[-1]),
            key=lambda params: scores[params][0],
        )
        uncoupled = min(
            (params for params in scores if not params[-1]),
            key=lambda params: scores[params][0],
        )
        selected.append((subject, held_target, connected, uncoupled, scores))
    return selected


def score_held_out(selected, held_bank, frequencies, channels):
    rows, plots = [], []
    alpha = (frequencies >= 8) & (frequencies <= 13)
    high = (frequencies >= 25) & (frequencies <= 35)
    posterior = [channels.tolist().index(name) for name in ("O1", "Oz", "O2")]
    for subject, observed, connected, uncoupled, scores in selected:
        row = {"subject_id": subject}
        predictions = {}
        for name, params in (
            ("baseline", BASELINE),
            ("connected", connected),
            ("uncoupled", uncoupled),
        ):
            fit_rmse, offset = scores[params]
            prediction = held_bank[params] + offset
            residual = prediction - observed
            row.update(
                {
                    f"{name}_drive": params[0],
                    f"{name}_b": params[1],
                    f"{name}_mix": params[2],
                    f"{name}_scale_offset_db": offset,
                    f"{name}_fit_rmse_db": fit_rmse,
                    f"{name}_held_out_rmse_db": float(np.sqrt(np.mean(residual**2))),
                    f"{name}_held_out_alpha_bias_db": float(
                        residual[posterior][:, alpha].mean()
                    ),
                    f"{name}_held_out_25_35_hz_bias_db": float(
                        residual[posterior][:, high].mean()
                    ),
                }
            )
            predictions[name] = prediction
        rows.append(row)
        plots.append((observed, predictions))
    return rows, plots


def save_report(output, rows, plots, frequencies, channels):
    with (output / "subject_fits.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    labels = {
        "baseline": "Initial connected",
        "connected": "Fitted connected",
        "uncoupled": "Fitted uncoupled",
    }
    errors = {
        name: np.array([row[f"{name}_held_out_rmse_db"] for row in rows])
        for name in labels
    }
    summary = {
        "n_participants": len(rows),
        "fit_seeds": FIT[2],
        "evaluation_seeds": EVAL[2],
        "fit_seconds_per_seed": FIT[1],
        "evaluation_seconds_per_seed": EVAL[1],
        "grid": GRID,
        "baseline": BASELINE,
        "held_out_rmse_db": {
            name: {
                "median": float(np.median(vals)),
                "q1": float(np.quantile(vals, 0.25)),
                "q3": float(np.quantile(vals, 0.75)),
            }
            for name, vals in errors.items()
        },
        "paired_gain_db": {},
    }
    for reference in ("baseline", "uncoupled"):
        gain = errors[reference] - errors["connected"]
        summary["paired_gain_db"][f"connected_vs_{reference}"] = {
            "median": float(np.median(gain)),
            "connected_lower_error": int(np.count_nonzero(gain > 0)),
            "ties": int(np.count_nonzero(gain == 0)),
        }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    colors = {"baseline": "#9A5518", "connected": "#1E6490", "uncoupled": "#697789"}
    fig, (paired, spectra) = plt.subplots(
        1, 2, figsize=(11.6, 4.3), layout="constrained"
    )
    x = errors["uncoupled"]
    y = errors["connected"]
    paired.scatter(x, y, c=colors["connected"], alpha=0.62, s=22)
    lo, hi = min(x.min(), y.min()), max(x.max(), y.max())
    margin = max((hi - lo) * 0.05, 0.1)
    limits = (lo - margin, hi + margin)
    paired.plot(limits, limits, color="0.5", linestyle="--", lw=1)
    paired.set(
        xlim=limits,
        ylim=limits,
        xlabel="Fitted uncoupled RMSE (dB)",
        ylabel="Fitted connected RMSE (dB)",
        title=f"Held-out error, n={len(rows)}",
    )
    example = int(np.argsort(y)[len(y) // 2])
    observed, predictions = plots[example]
    posterior = [channels.tolist().index(ch) for ch in ("O1", "Oz", "O2")]
    spectra.axvspan(8, 13, color="0.92")
    spectra.plot(
        frequencies, observed[posterior].mean(axis=0), color="black", label="EEG"
    )
    for name, prediction in predictions.items():
        spectra.plot(
            frequencies,
            prediction[posterior].mean(axis=0),
            label=labels[name],
            color=colors[name],
        )
    spectra.set(
        xlabel="Frequency (Hz)",
        ylabel="Mean posterior log PSD (dB)",
        title="Example near median connected error",
    )
    spectra.legend(fontsize=8)
    fig.savefig(output / "cohort_fit.png", dpi=170)
    plt.close(fig)
    print(json.dumps(summary["held_out_rmse_db"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--qc", type=Path, default=Path("preprocess_cohort/cohort_qc.csv")
    )
    parser.add_argument(
        "--lead",
        type=Path,
        default=Path("leadfield_pilot/tdbrain_schaefer200_leadfield.npz"),
    )
    parser.add_argument("--repo", type=Path, default=Path("PyTepFit"))
    parser.add_argument("--out", type=Path, default=Path("jr_fit_cohort"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Use at least one worker.")
    with np.load(args.lead) as data:
        matrix, channels = data["leadfield"], data["channels"]
    if (
        len(channels) != 26
        or len(set(channels)) != 26
        or matrix.shape != (26, 200)
        or not np.isfinite(matrix).all()
        or np.any(np.linalg.norm(matrix, axis=0) == 0)
        or not np.allclose(matrix.mean(axis=0), 0, atol=1e-10)
    ):
        raise ValueError("Expected a valid 26 × 200 average-referenced lead field.")
    targets, frequencies = load_targets(args.qc, channels)
    count, distance = [
        load_matrix(args.repo, suffix) for suffix in ("count", "distance")
    ]
    if not count.any() or np.any(distance[count > 0] < 2.5):
        raise ValueError("All connected edges require positive integer delays.")
    print(
        f"Validated {len(targets)} QC-passing recordings and matching PSDs.", flush=True
    )
    if args.check_only:
        return

    output = args.out.resolve()
    matrices = [
        args.repo / "data" / f"Schaefer2018_200Parcels_7Networks_{key}.csv"
        for key in ("count", "distance")
    ]
    cache = cache_folder(output, (args.lead, *matrices))
    candidates = [
        BASELINE,
        *(params + (coupled,) for params in GRID for coupled in (True, False)),
    ]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=((count, distance, matrix, frequencies), cache),
    ) as pool:
        fit_bank = bank_for(pool, candidates, FIT)
        selected = select_parameters(targets, fit_bank)
        winners = sorted(
            {BASELINE, *(row[2] for row in selected), *(row[3] for row in selected)}
        )
        held_bank = bank_for(pool, winners, EVAL)
    band = (frequencies >= 2) & (frequencies <= 35)
    rows, plots = score_held_out(selected, held_bank, frequencies[band], channels)
    save_report(output, rows, plots, frequencies[band], channels)
    print(f"Reports: {output}")


if __name__ == "__main__":
    main()
