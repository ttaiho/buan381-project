# Benchmarking regression and classification models

BUAN / ECON 381, Predictive Analytics & Big Data. Final project by Timothy Tai-Ho.

An interactive web page that benchmarks supervised learning models in sample and out of sample on two problems:

- **Regression:** predict a home's price per unit area in Sindian District, New Taipei City, from house age, distance to the nearest MRT station, nearby convenience stores, transaction date and location. Models: polynomials of degree 1 to 4 and a natural cubic spline in distance to MRT, a linear multivariate regression, and k-nearest neighbors. Error metric: RMSE.
- **Classification:** predict whether a City Hotel booking in Lisbon will be canceled from lead time, daily rate, special requests, previous cancellations, length of stay, adults, repeat-guest status and booking channel. Models: linear probability model, logit, probit, and k-nearest neighbors. Measures: accuracy at a 50% threshold and AUC.

Every model is estimated live in the browser from a seed the reader controls, selected by K-fold cross-validation on a training partition, reported on a holdout partition, and then tuned or regularized (ridge, lasso, number of knots, k).

**Live page:** https://ttaiho.github.io/buan381-project/  
**Repository:** https://github.com/ttaiho/buan381-project

## Files

```
index.html          the interactive activity (single file, works offline)
codebook.md         data sources, variables and every cleaning step
prompt-log.md       every AI prompt used to build the project
data/raw/           the downloaded files, unchanged
data/clean/         the cleaned files the page and the scripts use
data/partition/     rows, folds and page values exported from the page; the scripts' comparison output
scripts/            cleaning scripts; replication scripts (R and Python)
```

## How to run

Open `index.html` in any current browser. No installation or internet connection is needed.

To rebuild the cleaned data, run from this folder (Python 3 with pandas and openpyxl):

```
python scripts/clean_realestate.py
python scripts/clean_hotels.py
```

### Replication scripts

`scripts/replication.R` (base R, no packages) and `scripts/replication.py` (numpy, pandas, scipy) reproduce every coefficient and error in the page's two benchmark tables and two tuning tables: 218 values. They load the cleaned data, the partition files exported from the page, and the page's own values, then print each value beside the page's with the difference, flagging any difference beyond three significant digits.

```
Rscript scripts/replication.R
python scripts/replication.py
```

At the default settings (seed 10, 70% training, K = 5) both scripts reproduce all 218 values (largest difference about 6 × 10⁻⁹) and agree with each other to about 2 × 10⁻¹⁰.

To check other settings: on the page, set the seed, training share and K, click **Download training rows (CSV)** in Parts 3 and 7 and **Download this page's values (CSV)** in the Replication section, put the three files in `data/partition/`, and change `SETTING` at the top of each script.

The partition is loaded rather than re-drawn because the page, R and Python use different random number generators. The conventions both scripts follow (standardizing with the fitted rows' statistics, kNN tie-breaking, the λ grids, convergence tolerances) are stated at the top of each script.

## Data sources

- Yeh, I.-C., & Hsu, T.-K. (2018). Building real estate valuation models with comparative approach through case-based reasoning. *Applied Soft Computing*, 65, 260–271. UCI Machine Learning Repository, doi:10.24432/C5J30W.
- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49. doi:10.1016/j.dib.2018.11.126.
