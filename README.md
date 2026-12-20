# Jansen–Rit fitting for resting EEG

Can the same whole-brain model reproduce both the power spectrum of an EEG recording and the connections between channels? I tested this on eyes-closed TDBRAIN recordings from 102 healthy participants who passed quality control.

The model couples 200 cortical regions using the Schaefer connectivity and distance matrices from [PyTepFit](https://github.com/GriffithsLab/PyTepFit/tree/66b94e488c82478e6f302015b6cd8e8d9d33792a). A shared fsaverage lead field projects the simulated activity onto 26 EEG channels. The network follows [Momi et al.](https://doi.org/10.7554/eLife.83232), adapted here for resting EEG.

## Results

I selected parameters on the first 60% of each recording and evaluated them on the last 40% with new simulation seeds. The table shows both scores for each fit. Lower spectral error and higher connectivity correlation are better.

| Fit | Median PSD RMSE (dB) | Mean FC Pearson r |
|---|---:|---:|
| PSD, 12 candidates | 3.919 | −0.044 |
| PSD, 76 candidates | 3.584 | −0.040 |
| FC, 12 candidates | 4.999 | −0.011 |
| FC, 76 candidates | 6.135 | −0.021 |
| Mean of the other 101 participants | 2.984 | 0.204 |

The wider search reduced spectral error for 95 of 102 participants. The population average still predicted the spectrum better for 75 participants. Both predictions used one level adjustment estimated from the first block. The fitted models reproduced little of the individual FC pattern. These comparisons are exploratory because the same evaluation blocks were used in earlier experiments.

![Held-out FC and spectral error for the two searches](results/figures/cross_metric.png)

Grid uses 12 combinations of a, b and g. Ext adds 64 Sobol samples. C selects the lowest 0.7(1 − r) + 0.3 MSE across 325 channel pairs. PSD selects the lowest log-power RMSE across 26 channels and 2–35 Hz. Both use four-second windows with 50% overlap. FC uses signed pairwise orthogonalized amplitude envelope correlations at 8–13 Hz.

[All model scores](results/held_out.csv) · [Paired comparisons](results/statistical_comparisons.csv) · [Estimator checks](results/fc_estimator_validation.csv)

## Run

I used Python 3.12 on macOS. Run these commands from the repository root. Set TDBRAIN_DATA to the local directory containing TDBRAIN_participants_V3.xlsx and the participant folders. The EEG recordings require separate access to [TDBRAIN](https://doi.org/10.1038/s41597-022-01409-z).

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
git submodule update --init PyTepFit
export TDBRAIN_DATA="$HOME/Downloads/TDBRAIN_Dataset_V3_1"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/tdbrain_preprocess_cohort.py --dataset "$TDBRAIN_DATA"
python src/fit.py --smoke
python src/fit.py
python src/verify.py
```

The repository includes the shared lead field in `leadfield_pilot/`. Rebuilding it with `tdbrain_leadfield.py` is optional and downloads the anatomy and atlas. The smoke run uses four participants. The full run writes to runs/cohort and reuses cached simulations. The verification script checks the original 102-person analysis against the local cache.

## Scripts

All scripts are in src. The main analysis runs independently of the earlier pilot fits.

| Script | Purpose |
|---|---|
| tdbrain_pilot.py | Match healthy session-1 recordings and inspect one spectrum |
| tdbrain_preprocess_pilot.py | Reject artifacts and calculate spectra for one recording |
| tdbrain_preprocess_cohort.py | Run preprocessing across the cohort and record exclusions |
| tdbrain_leadfield.py | Build the 26 × 200 projection matrix |
| tdbrain_jr_smoke.py | Check the delayed network simulation |
| tdbrain_jr_fit_pilot.py and tdbrain_jr_check_fit.py | Run the initial parameter search and repeat it across seeds |
| tdbrain_jr_fit_cohort.py | Fit drive, inhibitory rate and noise mix |
| tdbrain_population_baseline.py | Compare the first cohort fit with a leave-one-out mean spectrum |
| tdbrain_jr_fit_abg.py | Fit excitatory rate, inhibitory rate and coupling strength |
| alpha_fc_check.py | Compare FC estimators on independent noise |
| fit.py | Run the matched PSD and FC searches, baselines and figures |
| verify.py | Recalculate scores and paired statistics from cached features |
| audit_results.py | Audit the earlier cohort fit using local spectra, fits and participant metadata |
