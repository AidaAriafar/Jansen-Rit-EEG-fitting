"""Check a small JR grid across noise realizations and two additional recordings."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import product
import json
from pathlib import Path

import numpy as np

from tdbrain_jr_fit_pilot import BASELINE, as_db, load_matrix, model_spectrum, rmse

PREVIOUS_WINNER = (220, 40)
FIT_SEEDS = (42, 43, 44)
CHECK_SEEDS = (101, 102, 103)
SESSIONS = {
    "pilot_1": Path("preprocess_pilot/pilot_spectra.npz"),
    "pilot_2": Path("preprocess_batch/pilot_2/pilot_spectra.npz"),
    "pilot_3": Path("preprocess_batch/pilot_3/pilot_spectra.npz"),
}


def setup(count, distance, matrix, frequencies):
    global model_inputs
    model_inputs = count, distance, matrix, frequencies


def run(job):
    params, seconds, seed = job
    count, distance, matrix, frequencies = model_inputs
    spectrum = model_spectrum(
        count, distance, matrix, seconds, seed, params, frequencies
    )
    return params, seed, spectrum


def spectra_for(executor, candidates, seeds, seconds):
    jobs = [(params, seconds, seed) for params, seed in product(candidates, seeds)]
    output = {params: {} for params in candidates}
    for params, seed, db in executor.map(run, jobs):
        output[params][seed] = db
    return output


def average_power(seed_spectra):
    return as_db(np.mean([10 ** (db / 10) for db in seed_spectra.values()], axis=0))


def load_target(path, key, channels, frequencies, band):
    with np.load(path) as data:
        if not np.array_equal(channels, data["channels"]):
            raise ValueError(f"Channel order mismatch in {path}")
        if not np.array_equal(frequencies, data["frequencies_hz"]):
            raise ValueError(f"Frequency grid mismatch in {path}")
        power = data[key + "_psd_uv2_per_hz"]
    if power.shape[0] == 0 or not np.isfinite(power).all():
        raise ValueError(f"No usable {key} spectra in {path}")
    return as_db(power.mean(axis=0)[:, band])


def statistics(observed, predicted, frequencies, posterior):
    alpha = (frequencies >= 8) & (frequencies <= 13)
    high = (frequencies >= 25) & (frequencies <= 35)
    return {
        "rmse_db": rmse(observed, predicted),
        "posterior_alpha_bias_db": float(
            (predicted[posterior][:, alpha] - observed[posterior][:, alpha]).mean()
        ),
        "posterior_25_35_hz_bias_db": float(
            (predicted[posterior][:, high] - observed[posterior][:, high]).mean()
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=Path("."))
    parser.add_argument("--repo", type=Path, default=Path("PyTepFit"))
    parser.add_argument("--out", type=Path, default=Path("jr_fit_check"))
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least one.")
    sessions = {name: args.project / path for name, path in SESSIONS.items()}
    for path in sessions.values():
        if not path.is_file():
            parser.error(f"Missing spectra file: {path}")
    with np.load(
        args.project / "leadfield_pilot/tdbrain_schaefer200_leadfield.npz"
    ) as lead:
        channels = lead["channels"]
        matrix = lead["leadfield"]
    with np.load(next(iter(sessions.values()))) as data:
        frequencies = data["frequencies_hz"]
    band = (frequencies >= 2) & (frequencies <= 35)
    posterior = [channels.tolist().index(ch) for ch in ("O1", "Oz", "O2")]
    count, distance = [load_matrix(args.repo, key) for key in ("count", "distance")]
    candidates = [BASELINE, *product((200, 220, 240), (30, 40, 50))]
    pilot = next(iter(sessions.values()))
    fit_key, held_key = "fit", "held_out"
    target = load_target(pilot, fit_key, channels, frequencies, band)

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=setup,
        initargs=(count, distance, matrix, frequencies),
    ) as executor:
        print(
            f"Fitting {len(candidates)} parameter pairs with {len(FIT_SEEDS)} seeds each.",
            flush=True,
        )
        fitted = spectra_for(executor, candidates, FIT_SEEDS, 14)
        means = {params: average_power(values) for params, values in fitted.items()}
        offsets = {
            params: float((target - mean).mean()) for params, mean in means.items()
        }
        scores = {
            params: rmse(target, mean + offsets[params])
            for params, mean in means.items()
        }
        best = min(candidates, key=scores.__getitem__)
        print(f"Selected on the first participant's fit block: {best}", flush=True)
        compared = list(dict.fromkeys((BASELINE, PREVIOUS_WINNER, best)))
        checked = spectra_for(executor, compared, CHECK_SEEDS, 26)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "search.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["drive", "b", "fit_rmse_db"])
        writer.writerows([*params, scores[params]] for params in candidates)
    summary = {
        "selected": best,
        "fit_seeds": FIT_SEEDS,
        "check_seeds": CHECK_SEEDS,
        "participants": {},
    }
    for subject, path in sessions.items():
        observed_fit = load_target(path, fit_key, channels, frequencies, band)
        observed_held = load_target(path, held_key, channels, frequencies, band)
        models = {}
        for params in compared:

            offset = float((observed_fit - means[params]).mean())
            by_seed = {
                str(seed): statistics(
                    observed_held, model + offset, frequencies[band], posterior
                )
                for seed, model in checked[params].items()
            }
            averaged = statistics(
                observed_held,
                average_power(checked[params]) + offset,
                frequencies[band],
                posterior,
            )
            models[f"{params[0]},{params[1]}"] = {
                "average_psd": averaged,
                "by_seed": by_seed,
            }
        summary["participants"][subject] = models
        baseline = models[f"{BASELINE[0]},{BASELINE[1]}"]["average_psd"]["rmse_db"]
        tuned = models[f"{best[0]},{best[1]}"]["average_psd"]["rmse_db"]
        print(
            f"{subject} held-out RMSE (averaged PSD): {baseline:.2f} → {tuned:.2f} dB"
        )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Reports: {args.out.resolve()}")


if __name__ == "__main__":
    main()
