"""Exploratory a,b,g PSD grid. Rates are nominal, gain is effective."""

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
DRIVE, MIX = 220, 10
A = (80, 100, 120)
B = (40, 50)
G = (500.01, 1000.01)
GRID = tuple(product(A, B, G))
CONTROL = tuple(product(A, B, (0.0,)))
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


def simulate(count, distance, seconds, burn, seed, a, b, gain):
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
    coupled = gain > 0
    mean_drive, mix = DRIVE, MIX
    excitatory_decay = 1 + a
    inhibitory_decay = 1 + b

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
                3.25 * excitatory_decay * 500 * np.tanh(firing_m / 500)
                - 2 * excitatory_decay * dm
                - excitatory_decay**2 * m
            )
            next_de = de + dt * (
                3.25 * excitatory_decay * 500 * np.tanh(firing_e / 500)
                - 2 * excitatory_decay * de
                - excitatory_decay**2 * e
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
    a, b, gain = params
    name, seconds, seeds = phase
    path = worker_cache / f"{name}_{a}_{b}_{gain}.npy"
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
    print(f"  {name}: a={a}, b={b}, g={gain}", flush=True)
    return params, spectrum


def bank_for(pool, candidates, phase):
    print(f"{phase[0]} bank: {len(candidates)} parameter sets.", flush=True)
    return dict(pool.map(cached_spectrum, ((params, phase) for params in candidates)))


def align_and_score(observed, predicted):
    offset = float((observed - predicted).mean())
    return float(np.sqrt(np.mean((observed - predicted - offset) ** 2))), offset


def references(path, targets):
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    index = {row["subject_id"]: row for row in rows}
    ids = [row[0] for row in targets]
    if len(index) != len(rows) or set(index) != set(ids):
        raise ValueError("Reference CSV and QC subjects must match exactly.")
    result = {}
    for key in ("connected", "uncoupled", "population_aligned", "population_raw"):
        values = np.array([float(index[s][key + "_held_out_rmse_db"]) for s in ids])
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Invalid reference errors")
        result["previous_" + key if key in ("connected", "uncoupled") else key] = values
    return result


def choose(targets, bank):
    selections = []
    for subject, fit, held in targets:
        row = {"subject_id": subject}
        for name, grid in (("abg", GRID), ("ab_zero_g", CONTROL)):
            scores = {p: align_and_score(fit, bank[p]) for p in grid}
            best = min(grid, key=lambda p: scores[p][0])
            row[name] = best
            row[name + "_fit_rmse_db"], row[name + "_offset_db"] = scores[best]
        selections.append(row)
    return selections


def report(output, targets, selections, bank, refs):
    errors = dict(refs)
    for name in ("abg", "ab_zero_g"):
        errors[name] = np.array(
            [
                np.sqrt(
                    np.mean((bank[row[name]] + row[name + "_offset_db"] - held) ** 2)
                )
                for row, (_, _, held) in zip(selections, targets)
            ]
        )
    rows = []
    for i, selection in enumerate(selections):
        row = dict(selection, drive=DRIVE, mix=MIX)
        for name in ("abg", "ab_zero_g"):
            a, b, g = row.pop(name)
            row.update({name + "_a": a, name + "_b": b, name + "_g": g})
        for key, values in errors.items():
            row[key + "_held_out_rmse_db"] = values[i]
        rows.append(row)
    with (output / "abg_subjects.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "n": len(rows),
        "a": A,
        "b": B,
        "effective_g": G,
        "effective_rates": "a+1, b+1",
        "drive": DRIVE,
        "mix": MIX,
        "fit": FIT,
        "evaluation": EVAL,
        "median_held_out_rmse_db": {k: float(np.median(v)) for k, v in errors.items()},
        "abg_vs_reference": {},
    }
    for key, values in errors.items():
        if key == "abg":
            continue
        diff = values - errors["abg"]
        summary["abg_vs_reference"][key] = {
            "abg_better": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()),
            "reference_better": int((diff < 0).sum()),
            "median_paired_gain_db": float(np.median(diff)),
        }
    result = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(result + "\n")
    print(result)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    labels = [
        ("previous_connected", "Previous JR"),
        ("population_aligned", "Aligned mean"),
        ("ab_zero_g", "Refitted JR, g=0"),
    ]
    for ax, (key, label) in zip(axes, labels):
        x, y = errors[key], errors["abg"]
        limits = (min(x.min(), y.min()) - 0.1, max(x.max(), y.max()) + 0.1)
        ax.plot(limits, limits, "--", color=".6")
        ax.scatter(x, y, alpha=0.65, s=18)
        ax.set(
            xlim=limits,
            ylim=limits,
            xlabel=label + " RMSE (dB)",
            ylabel="JR (a, b, g) RMSE (dB)",
            title=f"Lower error for {(y < x).sum()}/{len(x)}",
        )
    fig.savefig(output / "abg_comparison.png", dpi=170)
    plt.close(fig)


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
    parser.add_argument("--out", type=Path, default=Path("jr_fit_abg"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--reference",
        type=Path,
        default=Path("jr_population_baseline/population_baseline_by_subject.csv"),
    )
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
    refs = references(args.reference, targets)
    if args.check_only:
        return

    output = args.out.resolve()
    matrices = [
        args.repo / "data" / f"Schaefer2018_200Parcels_7Networks_{key}.csv"
        for key in ("count", "distance")
    ]
    cache = cache_folder(output, (args.lead, *matrices))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize_worker,
        initargs=((count, distance, matrix, frequencies), cache),
    ) as pool:
        fit_bank = bank_for(pool, GRID + CONTROL, FIT)

        selected = choose(targets, fit_bank)
        winners = sorted({row[key] for row in selected for key in ("abg", "ab_zero_g")})
        held_bank = bank_for(pool, winners, EVAL)
    report(output, targets, selected, held_bank, refs)
    print(f"Reports: {output}")


if __name__ == "__main__":
    main()
