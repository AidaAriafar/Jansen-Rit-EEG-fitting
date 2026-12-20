# Jansen-Rit EEG fitting

Fitting a whole-brain Jansen-Rit model to eyes-closed resting EEG from TDBRAIN, following [Momi et al. (2023)](https://doi.org/10.7554/eLife.83232).

## Progress

- Preprocessed 179 recordings, 102 passed QC.
- Built a shared lead field for 26 EEG channels and 200 cortical regions using MNE.
- Fitted a, b and g separately using PSD (2–35 Hz) and FC (8–13 Hz).
- Extended the parameter search from 12 to 76 combinations using Sobol sampling.

## Latest results

The extended search reduced median PSD RMSE from 3.92 to 3.58 dB, improving the fit for 95/102 participants. The population average still performs better (2.98 dB).

For FC, increasing the search space improved training correlation but didn't help on held-out data.

![Results](results/figures/cross_metric.png)

