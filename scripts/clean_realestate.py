"""
BUAN/ECON 381 project - cleaning script for the REGRESSION dataset.

Task: predict house price per unit area from property characteristics in order
to set a listing price or check an appraisal.

Source: Yeh, I.-C., & Hsu, T.-K. (2018). Building real estate valuation models
with comparative approach through case-based reasoning. Applied Soft Computing,
65, 260-271. UCI ML Repository, https://doi.org/10.24432/C5J30W

Run from the project folder:  python scripts/clean_realestate.py
Reads  data/raw/Real_estate_valuation_data_set_RAW.xlsx  (untouched download, never edited)
Writes data/clean/realestate_clean.csv  and prints a log of every step.
"""
import pandas as pd

RAW = "data/raw/Real_estate_valuation_data_set_RAW.xlsx"
OUT = "data/clean/realestate_clean.csv"

d = pd.read_excel(RAW)   # one sheet
print(f"Step 0  raw file: {len(d)} rows, {d.shape[1]} columns")

# Step 1: short, consistent names
d.columns = ["row_id", "trans_date", "house_age", "mrt_distance",
             "n_stores", "latitude", "longitude", "price"]
print("Step 1  renamed columns:", list(d.columns))

# Step 2: missing values and duplicates
n_missing = int(d.isna().sum().sum())
n_dupes = int(d.drop(columns="row_id").duplicated().sum())
print(f"Step 2  missing values: {n_missing}; duplicate rows (ignoring row_id): {n_dupes}")

# Step 3: drop one price entry error.
# Row 271 has price 117.5, 39 above the next-highest price (78.3) and above the
# Q3 + 3*IQR fence (103.3). Thirteen transactions within about 200 m of it, with
# similar age, MRT distance and store count, sold for 26.5 to 52.2.
q1, q3 = d["price"].quantile([0.25, 0.75])
fence = q3 + 3 * (q3 - q1)
print(f"Step 3  rows with price above Q3 + 3*IQR ({fence:.1f}):")
print(d[d["price"] > fence].to_string(index=False))
d = d[d["row_id"] != 271]
print(f"        dropped row_id 271 as a likely entry error: {len(d)} rows")

# Step 4: a categorical variable for coloring the scatter plots (display only,
# not a model input). The raw file has no categorical variable.
d["age_group"] = pd.cut(d["house_age"], bins=[-1, 10, 30, 100],
                        labels=["0-10 years", "10-30 years", "30+ years"]).astype(str)
print("Step 4  age_group from house_age (display only):")
print(d["age_group"].value_counts().sort_index().to_string())

# Step 5: summary and the key input
print(d.drop(columns=["row_id","age_group"]).describe().round(3).T)
corr = d.drop(columns=["row_id","age_group"]).corr()["price"].drop("price")
print("Correlation with price:")
print(corr.round(3).sort_values(key=abs, ascending=False).to_string())
print(f"Key input (highest |r| with price): {corr.abs().idxmax()}")

d.to_csv(OUT, index=False)
print(f"Wrote {OUT}: {len(d)} rows, {d.shape[1]} columns")
