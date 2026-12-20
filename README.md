# Jansen–Rit fitting for resting EEG

This study evaluates whether a whole-brain Jansen–Rit model can reproduce power spectral density (PSD) and functional connectivity (FC) in eyes-closed resting EEG. The analysis includes 102 healthy participants from [TDBRAIN (van Dijk et al., 2022)](https://doi.org/10.1038/s41597-022-01409-z) who passed quality control.

The model adapts the network of [Momi et al. (eLife, 2023)](https://doi.org/10.7554/eLife.83232) to resting EEG. It couples 200 Schaefer regions using the connectivity and distance matrices from [PyTepFit](https://github.com/GriffithsLab/PyTepFit/tree/66b94e488c82478e6f302015b6cd8e8d9d33792a). A shared fsaverage lead field projects regional activity onto 26 EEG channels. The parameters *a* and *b* control excitatory and inhibitory synaptic decay rates (implemented as *a* + 1 and *b* + 1 per second). The gain *g* scales coupling between regions.

## Analysis

- Preprocessed 179 recordings, of which 102 passed quality control.
- Fitted `a`, `b` and `g` using PSD (2–35 Hz) and FC (8–13 Hz) separately.
- Expanded the parameter search from 12 to 76 combinations using Sobol sampling.
- Compared both approaches against the population mean using a 60/40 temporal split.

## Results

The table reports median spectral error and mean FC correlation on the held-out 40% of each recording. The population prediction averages the other 101 participants.

| Fitting method | PSD RMSE (dB) ↓ | FC Pearson r ↑ |
|---|---:|---:|
| PSD | 3.919 | −0.044 |
| PSD (expanded) | 3.584 | −0.040 |
| FC | 4.999 | −0.011 |
| FC (expanded) | 6.135 | −0.021 |
| Population mean | 2.984 | 0.204 |

Expanding the search improved PSD fitting for 95/102 participants. FC fitting remains challenging, with little improvement on held-out data.

![Held-out FC and spectral error for both searches](results/figures/cross_metric.png)

More results are available in [results/](results/).

## Main workflow

Run from the repository root with Python 3.12 on macOS. The TDBRAIN recordings require separate access. Adjust `TDBRAIN_DATA` to point to the directory containing `TDBRAIN_participants_V3.xlsx` and the participant folders.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -c requirements-lock.txt
git submodule update --init PyTepFit
export TDBRAIN_DATA="/path/to/TDBRAIN_Dataset_V3_1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/tdbrain_preprocess_cohort.py --dataset "$TDBRAIN_DATA"
python src/fit.py --smoke
python src/fit.py
python src/verify.py
```

Preprocessing uses `tdbrain_pilot.py` for recording selection and `tdbrain_preprocess_pilot.py` for individual recordings. The shared lead field is included in `leadfield_pilot/`. Rebuilding it with `tdbrain_leadfield.py` requires anatomy and atlas downloads.

The optional smoke run uses four participants. Check it with `python src/verify.py --run runs/smoke`. By default, verification reads the full run in `runs/cohort/`, including its local feature cache. Use `python src/verify.py --reference` to also check the published 102-person counts and held-out scores. The aggregate files alone cannot reproduce these checks.

## Earlier experiments

The earlier PSD searches fit drive, inhibitory rate and noise mix (`tdbrain_jr_fit_cohort.py`) or *a*, *b* and *g* (`tdbrain_jr_fit_abg.py`). The main workflow imports their simulation functions and checks them against each other. It also checks the FC estimator against `alpha_fc_check.py` and MNE. These scripts need no separate run. `tdbrain_population_baseline.py` compares the earlier cohort fit with a leave-one-out mean spectrum.

`audit_results.py` audits the earlier drive, rate and noise experiment. It requires the participant workbook, `preprocess_cohort/cohort_qc.csv`, per-recording `pilot_spectra.npz` files, `jr_fit_cohort/subject_fits.csv`, the matching held-out spectra under `jr_fit_cohort/bank/`, the shared lead field and PyTepFit matrices. Pass the workbook with `--participants` and select the matching bank directory with `--bank` if several exist. Keep the audit reports local.
