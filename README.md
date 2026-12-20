# Jansen–Rit fitting for resting EEG

Fitting a whole-brain Jansen–Rit model to eyes-closed resting EEG from 102 healthy participants in the [TDBRAIN dataset](https://doi.org/10.1038/s41597-022-01409-z).

The model uses 200 cortical regions, connectivity and distance matrices from [PyTepFit](https://github.com/GriffithsLab/PyTepFit), and a template lead field for 26 EEG channels, following [Momi et al. (2023)](https://doi.org/10.7554/eLife.83232).

## Current progress

- Preprocessed 179 recordings, of which 102 passed quality control.
- Fitted `a`, `b` and `g` using PSD (2–35 Hz) and FC (8–13 Hz) separately.
- Expanded the parameter search from 12 to 76 combinations using Sobol sampling.
- Compared both approaches against the population mean using a 60/40 temporal split.

## Results

| Fitting method | PSD RMSE (dB) ↓ | FC Pearson r ↑ |
|---|---:|---:|
| PSD | 3.919 | −0.044 |
| PSD (expanded) | 3.584 | −0.040 |
| FC | 4.999 | −0.011 |
| FC (expanded) | 6.135 | −0.021 |
| Population mean | 2.984 | 0.204 |

Expanding the search improved PSD fitting for 95/102 participants. FC fitting remains challenging, with little improvement on held-out data.

![Results](results/figures/cross_metric.png)

More results are available in [results/](results/).

## Running the code

```bash
pip install -r requirements.txt
git submodule update --init PyTepFit

export TDBRAIN_DATA="/path/to/TDBRAIN_Dataset_V3_1"

python src/tdbrain_preprocess_cohort.py --dataset "$TDBRAIN_DATA"
python src/fit.py
python src/verify.py
