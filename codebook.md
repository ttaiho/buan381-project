# Codebook

BUAN / ECON 381 project. Data sources, variables, and every cleaning step for the two datasets used in `index.html`.

| Task | Dataset | Raw file | Cleaned file | Rows |
|---|---|---|---|---|
| Regression | Real estate valuation, New Taipei City | `data/raw/Real_estate_valuation_data_set_RAW.xlsx` | `data/clean/realestate_clean.csv` | 413 |
| Classification | Hotel booking cancellations, Lisbon | `data/raw/Hotel_Bookings_RAW.csv` | `data/clean/hotels_clean.csv` | 1,500 |

Raw files are kept exactly as downloaded. The cleaned files are produced by `scripts/clean_realestate.py` and `scripts/clean_hotels.py`, run from the project folder.

## Codebook: Real estate valuation (regression task)

**Source.** Yeh, I.-C., & Hsu, T.-K. (2018). Building real estate valuation models with comparative approach through case-based reasoning. *Applied Soft Computing*, 65, 260-271. Data: UCI Machine Learning Repository, https://doi.org/10.24432/C5J30W
**Downloaded file.** `Real estate valuation data set.xlsx` (one sheet, 414 rows, 8 columns), saved untouched as `data/raw/Real_estate_valuation_data_set_RAW.xlsx`.
**Collected.** Market transaction records from Sindian (Xindian) District, New Taipei City, Taiwan, August 2012 to July 2013, compiled by the authors.
**One row =** one residential real estate transaction.
**Cleaning script.** `scripts/clean_realestate.py` (Python, pandas). Output: `data/clean/realestate_clean.csv`, 413 rows, 9 columns.

### Variables in the cleaned file

| Name | Raw name | Role | Type | Units | Definition |
|---|---|---|---|---|---|
| row_id | No | ID | integer | - | Row number in the raw file (kept so dropped rows can be traced; not a model input) |
| trans_date | X1 transaction date | Input | numeric | decimal year | Date of sale; the fraction is month/12, e.g. 2013.250 = March 2013, 2013.500 = June 2013 |
| house_age | X2 house age | Input | numeric | years | Age of the building at sale |
| mrt_distance | X3 distance to the nearest MRT station | Input | numeric | meters | Distance to the nearest Mass Rapid Transit (subway) station. **Key input** |
| n_stores | X4 number of convenience stores | Input | numeric (count) | stores | Convenience stores within walking distance |
| latitude | X5 latitude | Input | numeric | degrees | Geographic coordinate |
| longitude | X6 longitude | Input | numeric | degrees | Geographic coordinate |
| age_group | (derived) | Display only | categorical, 3 levels | - | House age group: "0-10 years" (age ≤ 10), "10-30 years" (10 < age ≤ 30), "30+ years" (age > 30). Colors the scatter plots; **not a model input** |
| price | Y house price of unit area | Output | numeric, continuous | 10,000 New Taiwan Dollars per ping | Sale price per unit area; 1 ping = 3.3 m², so 37.9 = NT$379,000 per ping |

All six inputs enter the models as numeric. `n_stores` is a count (0 to 10) and is treated as numeric, not as categories, because more stores is an ordered "more".

### Cleaning log

| Step | Action | Rows after | Reason |
|---|---|---|---|
| 0 | Load raw file | 414 | - |
| 1 | Rename columns to short names | 414 | Readability in code and on the page |
| 2 | Check missing values and duplicate rows | 414 | None found (0 missing, 0 duplicates) |
| 3 | Drop row_id 271 (price 117.5) | 413 | Likely entry error, see below |
| 4 | Add `age_group` from `house_age`: 110 / 209 / 94 homes | 413 | The raw file has no categorical variable; the regression scatter needs one to color points by |

**Why row 271 was dropped.** Its price, 117.5, is 39 above the next-highest price in the file (78.3) and above the Q3 + 3 × IQR fence (103.3). Thirteen other transactions within about 200 m of it, with similar house age (0 to 18 years), MRT distance (170 to 351 m) and store count (1), sold for 26.5 to 52.2. Nothing in its inputs explains a price two to four times its neighbors', and a single point this far out would pull the degree-3 and degree-4 polynomials toward it. All other rows are kept.

### Summary of the cleaned data (413 rows)

| Variable | Mean | Median | SD | Min | Max | Correlation with price |
|---|---|---|---|---|---|---|
| price | 37.79 | 38.40 | 13.05 | 7.60 | 78.30 | 1.000 |
| mrt_distance | 1,085.90 | 492.23 | 1,262.98 | 23.38 | 6,488.02 | **−0.694** |
| n_stores | 4.10 | 4.00 | 2.95 | 0 | 10 | 0.613 |
| latitude | 24.969 | 24.971 | 0.012 | 24.932 | 25.015 | 0.564 |
| longitude | 121.533 | 121.539 | 0.015 | 121.474 | 121.566 | 0.549 |
| house_age | 17.73 | 16.10 | 11.40 | 0 | 43.8 | −0.211 |
| trans_date | 2013.149 | 2013.167 | 0.282 | 2012.667 | 2013.583 | 0.082 |

**Key input:** `mrt_distance` has the highest absolute correlation with price (−0.694). The relationship is curved: price falls steeply over the first kilometer and flattens beyond it. Its mean (1,086 m) is more than twice its median (492 m), a strong right skew.

### Leakage check

No variable is recorded after the sale or derived from the price, so none was removed for leakage. Every input is known when a property is listed.


## Codebook: Hotel booking cancellations (classification task)

**Source.** Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
**Downloaded from.** Kaggle mirror, https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand (119,390 rows, 32 columns), saved untouched as `data/raw/Hotel_Bookings_RAW.csv`.
**Collected.** Extracted from the hotels' property management systems by the authors; arrivals July 2015 to August 2017.
**One row =** one booking at the City Hotel (Lisbon).
**Cleaning script.** `scripts/clean_hotels.py` (Python, pandas). Output: `data/clean/hotels_clean.csv`, 1,500 rows, 10 columns.

### Variables in the cleaned file

| Name | Role | Type | Units | Definition |
|---|---|---|---|---|
| row_id | ID | integer | - | Row number in the cleaned sample (not a model input) |
| canceled | Output | binary | 0/1 | 1 = booking was canceled (raw: `is_canceled`) |
| lead_time | Input | numeric | days | Days between booking date and arrival date |
| adr | Input | numeric | EUR per night | Average daily rate (raw: `adr`) |
| special_requests | Input | numeric (count) | requests | Number of special requests, e.g. twin bed, high floor (raw: `total_of_special_requests`) |
| prev_cancellations | Input | numeric (count) | bookings | Earlier bookings by the customer that were canceled (raw: `previous_cancellations`) |
| total_nights | Input | numeric (count) | nights | `stays_in_week_nights` + `stays_in_weekend_nights` |
| adults | Input | numeric (count) | people | Number of adults |
| repeated_guest | Input | binary, entered as numeric | 0/1 | 1 = guest has stayed before (raw: `is_repeated_guest`) |
| online_ta | Input | binary, entered as numeric | 0/1 | 1 = booked through an online travel agent (`market_segment` = "Online TA") |

Both 0/1 inputs enter the models as numbers; a 0/1 variable is the same as a single indicator variable.

### Cleaning log

| Step | Action | Rows after | Reason |
|---|---|---|---|
| 0 | Load raw file | 119,390 | - |
| 1 | Keep `hotel` = "City Hotel" | 79,330 | The two hotels have different guests and prices; one population |
| 2 | Drop exact duplicate rows | 53,428 | No booking ID, so identical rows cannot be told apart (mostly repeated group-block entries) |
| 3 | Drop missing `children`, zero total guests, `adr` <= 0 or >= 1000, `market_segment` = "Undefined" | 52,316 | Data errors (one `adr` = 5,400) |
| 4 | Create `total_nights` and `online_ta`; rename; keep 1 output + 8 inputs | 52,316 | See variables removed below |
| 5 | Random sample of 1,500 rows, `random_state = 381` | 1,500 | So all models can be re-estimated live in the browser |

**Result:** 468 canceled (31.2%), 1,032 not canceled (68.8%). Baseline accuracy from always predicting "not canceled": 68.8%.

### Variables removed

| Variable | Reason |
|---|---|
| reservation_status, reservation_status_date | **Leakage.** Record the cancellation itself |
| assigned_room_type, booking_changes, days_in_waiting_list | **Leakage.** Can change after the booking is made |
| required_car_parking_spaces | **Leakage.** 0 of 1,926 City Hotel bookings with parking canceled; appears to be recorded at arrival |
| deposit_type | Near-perfect separation: 99.8% of non-refundable bookings canceled, so logit and probit coefficients do not converge |
| agent, company, country | High-cardinality codes |
| customer_type, other market_segment levels, distribution_channel, room types | Small categories (some under 10 rows in the sample) leave empty categories in CV folds; `online_ta` keeps the main segment effect |
| hotel | Constant after step 1 |
| stays_in_week_nights, stays_in_weekend_nights | Combined into `total_nights` |
| arrival date fields, children, babies, meal, previous_bookings_not_canceled | Not used, to keep the input set small enough to read on one page |

### Note for the replication scripts

R and Python draw different random samples even with the same seed, so the sample is drawn **once** here and saved. Both replication scripts and the HTML page read `hotels_clean.csv`; they do not re-sample.


## Partition files

`data/partition/realestate_partition_seed10_train70_K5.csv` and `data/partition/hotels_partition_seed10_train70_K5.csv` were exported from the page with its **Download training rows (CSV)** buttons at the default settings: seed 10, 70% training, K = 5.

| Column | Definition |
|---|---|
| row_id | Matches `row_id` in the cleaned file |
| partition | `train` or `holdout` |
| fold | Cross-validation fold 1 to 5 for a training row; 0 for a holdout row |

| File | Training | Holdout | Rows per fold |
|---|---|---|---|
| realestate | 289 | 124 | 58, 58, 58, 58, 57 |
| hotels | 1,050 | 450 | 210 each |

The page draws the partition with its own seeded random number generator. R and Python use different generators, so the replication scripts load these files instead of re-drawing the split.
