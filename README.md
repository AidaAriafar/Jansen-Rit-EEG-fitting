# Fitting a whole-brain Jansen–Rit model to resting-state EEG

This repository is an end-to-end research prototype for fitting a 200-region
whole-brain Jansen–Rit (JR) model to eyes-closed resting EEG from the TDBRAIN
dataset.

The central question is simple: **does a structurally connected whole-brain
model reproduce the held-out EEG spectrum better than the same neural masses
without long-range coupling?**

The current answer is encouraging, but deliberately not overstated. The
connected model has the lowest held-out log-PSD RMSE and locates the posterior
alpha peak more accurately. Some correlation-based shape measures, however,
slightly favor the uncoupled control. This is a successful proof of concept,
not yet a finished physiological inference pipeline.

![Held-out cohort fit](jr_fit_cohort/cohort_fit.png)

## What is in the model?

- **Data:** TDBRAIN V3, healthy participants, session 1, eyes-closed rest
  (`restEC`).
- **Cortex:** 200 Schaefer parcels.
- **Local dynamics:** one Jansen–Rit neural mass per parcel.
- **Long-range coupling:** group-level structural count and distance matrices
  from the PyTepFit/eLife workflow.
- **EEG observation model:** a template `fsaverage` lead field projected to the
  26 TDBRAIN scalp channels and average-referenced.
- **Fit domain:** 2–35 Hz log power spectral density (PSD).
- **Validation:** parameters and a single dB scale offset are estimated on the
  first 60% of each recording; performance is reported on the final 40% using
  fresh simulation seeds.
- **Controls:** an initial connected baseline and an independently fitted
  uncoupled model.

```mermaid
flowchart LR
    A[TDBRAIN restEC BDF + metadata] --> B[Healthy session-1 cohort]
    B --> C[Artifact screen, filtering, average reference]
    C --> D[Fit and held-out Welch PSDs]
    E[HCP structural count + distance] --> F[200-node JR network]
    G[Template Schaefer-200 lead field] --> H[Simulated 26-channel EEG]
    F --> H
    D --> I[Frequency-domain fitting]
    H --> I
    I --> J[Connected vs uncoupled held-out evaluation]
```

## Main cohort result

The metadata contained 183 healthy session-1 participants. Of these, 102
passed the provisional duration/QC criteria, 77 were excluded by QC, and four
did not have a matching `restEC` BDF file.

Lower RMSE is better.

| Model | Median held-out RMSE | IQR |
|---|---:|---:|
| Initial connected baseline | 6.132 dB | 5.571–6.712 |
| Fitted uncoupled | 4.707 dB | 4.231–5.106 |
| **Fitted connected** | **4.238 dB** | **3.906–4.555** |

The fitted connected model:

- beat the initial baseline in **102/102** participants;
- reduced median error by **1.949 dB** relative to baseline;
- beat the fitted uncoupled control in **72/102** participants;
- improved median error by **0.400 dB** relative to the uncoupled control;
- had a bootstrap 95% CI of **0.239–0.580 dB** for that median paired gain;
- showed almost no fit-to-held-out degradation (median **+0.012 dB**).

The richer audit also found that the connected model estimated posterior alpha
peak frequency better in 96/102 participants. In contrast, the uncoupled model
had a slightly higher overall spectral-shape correlation in 91/102
participants. In other words, the scientific conclusion depends on what
“better fit” is intended to mean; RMSE, peak placement, correlation, and
topography should all be reported.

![Independent audit summary](reports/audit_summary.png)

Full numerical outputs are in [`jr_fit_cohort/`](jr_fit_cohort/), and the
independent audit is in [`reports/audit_metrics.json`](reports/audit_metrics.json).
A detailed Persian report is available as
[`PDF`](reports/TDBRAIN_JR_validation_report_FA.pdf) and
[`DOCX`](reports/TDBRAIN_JR_validation_report_FA.docx).

## Repository map

| Path | Purpose |
|---|---|
| `tdbrain_pilot.py` | Match healthy session-1 `restEC` recordings and make an initial PSD check. |
| `tdbrain_preprocess_pilot.py` | Preprocess and QC one recording; split it into fit and held-out blocks. |
| `tdbrain_preprocess_cohort.py` | Apply the pilot preprocessing to the healthy cohort and write `cohort_qc.csv`. |
| `tdbrain_leadfield.py` | Build the template 26 × 200 Schaefer lead field. |
| `tdbrain_jr_smoke.py` | Run a source-space JR sanity check. |
| `tdbrain_jr_fit_pilot.py` | Fit a small two-parameter pilot grid. |
| `tdbrain_jr_check_fit.py` | Check the pilot winner across seeds and additional recordings. |
| `tdbrain_jr_fit_cohort.py` | Fit connected and uncoupled grids for all QC-passing participants. |
| `leadfield_pilot/` | The generated template lead field used for the cohort result. |
| `preprocess_cohort/cohort_qc.csv` | Cohort inclusion/QC summary. |
| `jr_fit_cohort/` | Subject-level fits, group summary, plot, and small model-spectrum cache. |
| `jr_fit_pilot/`, `jr_fit_check/`, `jr_smoke/` | Pilot and validation outputs. |
| `reports/` | Independent audit figures, metrics, and the supervisor-ready report. |
| `PyTepFit/` | Upstream submodule pinned to the exact revision used here. |
| `tools/validate_results.py` | Dependency-free consistency checks used by CI. |
| `tools/audit_results.py` | Recompute the extended statistics and audit figures when participant PSDs are available. |

## Data policy

Raw TDBRAIN recordings are **not** committed to this repository. The per-person
preprocessed PSD archives and raw-review plots are also excluded because they
are large, are regenerated by the pipeline, and should follow the dataset's
data-governance terms.

To reproduce the analysis, obtain TDBRAIN V3 separately and keep the following
outside Git:

```text
TDBRAIN_Dataset_V3_1/
├── TDBRAIN_participants_V3.xlsx
└── .../sub-*_ses-01_task-restEC*_eeg.bdf
```

The tracked CSV files contain only the pseudonymous TDBRAIN IDs needed to join
QC and model-fit outputs. Do not add participant workbooks, BDF/EDF files,
per-subject PSD archives, checkpoints, or preprocessing logs to commits.

## Reproduce the workflow

### 1. Clone and create an environment

Python 3.12 was used for the reported run.

```bash
git clone --recurse-submodules https://github.com/AidaAriafar/Jansen-Rit-EEG-fitting.git
cd Jansen-Rit-EEG-fitting

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If the repository was cloned without submodules:

```bash
git submodule update --init --recursive
```

`requirements-lock.txt` records the exact environment used for the current
results. `requirements.txt` contains the direct dependencies needed by this
pipeline.

### 2. Confirm the cohort inventory

```bash
python tdbrain_pilot.py \
  /path/to/TDBRAIN_Dataset_V3_1 \
  /path/to/TDBRAIN_participants_V3.xlsx \
  --inventory-only
```

The current code defines “healthy” conservatively: both `indication` and
`formal_status` must be `HEALTHY`, and `sessID` must equal 1.

### 3. Preprocess the cohort

```bash
python tdbrain_preprocess_cohort.py \
  --dataset /path/to/TDBRAIN_Dataset_V3_1 \
  --participants /path/to/TDBRAIN_participants_V3.xlsx \
  --out preprocess_cohort
```

For each recording, the current pilot pipeline:

1. keeps the 26 expected scalp channels at 500 Hz;
2. flags one-second epochs if any scalp channel is non-finite, flatter than
   0.5 µV peak-to-peak, or larger than 150 µV peak-to-peak;
3. adds one second of exclusion margin on both sides;
4. splits time 60/40 into fit and held-out blocks;
5. band-pass filters clean runs from 1–40 Hz and average-references them;
6. estimates Welch PSDs in four-second windows with 50% overlap;
7. requires at least 60 usable seconds in total and 20 seconds in each block.

This is a deliberately transparent **provisional** QC pipeline. Before using
the results for publication-level inference, add robust bad-channel handling,
ocular/muscle artifact removal, interpolation, and standardized QC reports.

### 4. Use or rebuild the lead field

The exact lead field used in the cohort result is already tracked at:

```text
leadfield_pilot/tdbrain_schaefer200_leadfield.npz
```

To rebuild it from a newly generated spectra file:

```bash
python tdbrain_leadfield.py \
  --spectra preprocess_cohort/<SUBJECT_ID>/pilot_spectra.npz \
  --repo PyTepFit \
  --out leadfield_pilot
```

The script downloads the official Schaefer annotations and MNE `fsaverage`
assets, verifies atlas checksums, constructs a fixed-orientation BEM forward
solution, averages sources within each parcel, and applies the same average
reference as the empirical data.

### 5. Verify inputs without running the expensive fit

```bash
python tdbrain_jr_fit_cohort.py \
  --qc preprocess_cohort/cohort_qc.csv \
  --lead leadfield_pilot/tdbrain_schaefer200_leadfield.npz \
  --repo PyTepFit \
  --check-only
```

This validates channel order, sample rate, frequency grid, all 102 empirical
PSD archives, the lead field, and both connectome matrices.

### 6. Fit the cohort

```bash
python tdbrain_jr_fit_cohort.py \
  --qc preprocess_cohort/cohort_qc.csv \
  --lead leadfield_pilot/tdbrain_schaefer200_leadfield.npz \
  --repo PyTepFit \
  --out jr_fit_cohort \
  --workers 4
```

The fit grid is:

- mean drive: `{220, 240}`;
- inhibitory parameter `b`: `{40, 50}`;
- colored-noise mixture: `{0, 5, 10}`;
- connected and uncoupled versions of every combination;
- initial connected baseline: `(drive=0, b=50, mix=0)`.

Selection uses three 14-second simulations with seeds 42–44. Held-out
evaluation uses three new 26-second simulations with seeds 101–103. The model
spectrum cache is content-addressed so interrupted runs can resume safely.

## How to read the fit

The objective is the RMSE between empirical and simulated 26-channel log-PSDs
from 2–35 Hz. A single constant dB offset is estimated from the fit block and
then frozen for held-out evaluation. Therefore:

- the model is being judged primarily on **spectral shape and relative spatial
  distribution**;
- it is **not** predicting absolute EEG power without calibration;
- a lower held-out RMSE supports generalization to a later temporal block, not
  necessarily to another cohort or recording site.

The current connected optimum often lands on the edge of the parameter grid,
and every uncoupled optimum uses `b=50` and `mix=0`. Treat fitted parameters as
engineering parameters for now, not as participant-level biomarkers or direct
estimates of excitation/inhibition balance.

## What should happen next?

The most important next steps are:

1. replace the provisional artifact screen with a validated TDBRAIN/EEG
   preprocessing workflow;
2. widen and refine the parameter search, especially coupling gain and
   conduction speed;
3. evaluate multiple objectives: RMSE, correlation, alpha peak/power,
   cross-spectrum, coherence, and functional connectivity;
4. compare the real HCP topology against shuffled and degree-preserving null
   connectomes, not only the uncoupled control;
5. perform parameter-recovery and sensitivity analyses before interpreting
   parameter values;
6. validate the complete model-selection procedure on an independent cohort or
   untouched participant split.

## Automated consistency check

The repository includes a lightweight validator that does not need the raw EEG
or scientific Python packages:

```bash
python tools/validate_results.py
```

It checks that the QC table contains 183 unique participants, that exactly 102
pass IDs match the 102 fitted IDs, that all reported values are finite, and that
the medians in `summary.json` agree with `subject_fits.csv`. GitHub Actions runs
this check and compiles all project scripts on every push.

To recompute the full audit after regenerating the per-participant PSD files:

```bash
python tools/audit_results.py \
  --project . \
  --participants /path/to/TDBRAIN_participants_V3.xlsx \
  --out reports
```

## Scientific provenance

The network architecture and structural matrices were adapted from:

- Momi D. et al. *TMS-evoked responses are driven by recurrent large-scale
  network dynamics.* eLife 12:e83232 (2023).
  <https://doi.org/10.7554/eLife.83232>
- GriffithsLab/PyTepFit, pinned here to commit
  `66b94e488c82478e6f302015b6cd8e8d9d33792a`.

The EEG dataset is described in:

- van Dijk H. et al. *The two decades brainclinics research archive for
  insights in neurophysiology (TDBRAIN) database.* Scientific Data (2022).
  <https://doi.org/10.1038/s41597-022-01409-z>

This project is a frequency-domain resting-state adaptation of the eLife
workflow, not a literal reproduction of its TMS-evoked time-domain fitting.
