"""
BUAN/ECON 381 project - cleaning script for the CLASSIFICATION dataset.

Task: predict whether a City Hotel booking will be canceled (is_canceled = 1)
from information known when the booking is made.

Source: Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand
datasets. Data in Brief, 22, 41-49. https://doi.org/10.1016/j.dib.2018.11.126
Kaggle mirror: https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand

Run from the project folder:  python scripts/clean_hotels.py
Reads  data/raw/Hotel_Bookings_RAW.csv  (untouched download, never edited)
Writes data/clean/hotels_clean.csv  and prints a log of every step.
"""
import pandas as pd

RAW = "data/raw/Hotel_Bookings_RAW.csv"
OUT = "data/clean/hotels_clean.csv"
SEED = 381          # seed for the random sample; recorded in the codebook
SAMPLE_N = 1500     # rows kept so the page can re-run cross-validation live

d = pd.read_csv(RAW)
print(f"Step 0  raw file: {len(d):,} rows, {d.shape[1]} columns")

# Step 1: one hotel only (the two hotels have different guests and prices)
d = d[d["hotel"] == "City Hotel"]
print(f"Step 1  keep City Hotel only: {len(d):,} rows")

# Step 2: drop exact duplicate rows (the file has no booking ID, so identical
# rows cannot be told apart; most are repeated group-block entries)
d = d.drop_duplicates()
print(f"Step 2  drop exact duplicates: {len(d):,} rows")

# Step 3: drop data errors
d = d[d["children"].notna()]                                   # missing children count
d = d[(d["adults"] + d["children"] + d["babies"]) > 0]         # bookings with zero guests
d = d[(d["adr"] > 0) & (d["adr"] < 1000)]                      # zero/negative rate or the 5,400 entry error
d = d[d["market_segment"] != "Undefined"]
print(f"Step 3  drop missing children, zero guests, adr <= 0 or >= 1000, undefined segment: {len(d):,} rows")

# Step 4: build inputs
d["total_nights"] = d["stays_in_week_nights"] + d["stays_in_weekend_nights"]
# booked through an online travel agent (36% cancel vs 12-20% for other segments)
d["online_ta"] = (d["market_segment"] == "Online TA").astype(int)

keep = {
    "is_canceled": "canceled",                 # OUTPUT, 0/1
    "lead_time": "lead_time",                  # days between booking and arrival
    "adr": "adr",                              # average daily rate, EUR
    "total_of_special_requests": "special_requests",
    "previous_cancellations": "prev_cancellations",
    "total_nights": "total_nights",
    "adults": "adults",
    "is_repeated_guest": "repeated_guest",     # 0/1
    "online_ta": "online_ta",                  # 0/1, from market_segment
}
d = d[list(keep)].rename(columns=keep)
# Removed on purpose (see codebook):
#   reservation_status, reservation_status_date  -> LEAKAGE: they record the cancellation itself
#   assigned_room_type, booking_changes, days_in_waiting_list -> LEAKAGE: can change after booking
#   required_car_parking_spaces -> LEAKAGE: 0 of 1,926 bookings with parking canceled; recorded at arrival
#   deposit_type -> near-perfect separation (Non Refund ~99.8% canceled), breaks logit/probit
#   agent, company, country -> high-cardinality IDs/codes
#   customer_type, other market_segment levels -> tiny categories (some < 10 rows in the sample)
#     would leave empty categories in some CV folds; online_ta captures the main segment effect
print(f"Step 4  keep 1 output + 8 inputs: {d.shape[1]} columns")

# Step 5: random sample so the browser can compute everything live
d = d.sample(n=SAMPLE_N, random_state=SEED).reset_index(drop=True)
d.insert(0, "row_id", range(1, len(d) + 1))
print(f"Step 5  random sample, seed {SEED}: {len(d):,} rows")

share = d["canceled"].mean()
print(f"Class balance: canceled = {share:.1%}, not canceled = {1 - share:.1%}")
print(f"Baseline accuracy (always predict 'not canceled'): {1 - share:.1%}")
print(d.describe().round(2).T)

d.to_csv(OUT, index=False)
print(f"Wrote {OUT}")
