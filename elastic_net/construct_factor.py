
import numpy as np
import pandas as pd
from pathlib import Path


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parent

INPUT_FILE = BASE / "elastic_net_predictions.csv"

DECILE_OUTPUT = BASE / "elastic_net_decile_returns.csv"

FACTOR_OUTPUT = BASE / "elastic_net_factor.csv"


# ============================================================
# 2. LOAD PREDICTIONS
# ============================================================

print("Loading Elastic Net predictions...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(INPUT_FILE)

df = pd.read_csv(INPUT_FILE)

df["date"] = pd.to_datetime(df["date"])

df["return_month"] = pd.to_datetime(df["return_month"])

print(f"Loaded {len(df):,} observations.")


# ============================================================
# 3. CHECK DATA
# ============================================================

required_columns = [
    "date",
    "return_month",
    "permno",
    "me",
    "ret_exc_lead1m",
    "prediction"
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.duplicated(["date", "permno"]).any():
    raise ValueError(
        "Duplicate PERMNO observations within formation month."
    )

# Keep valid observations.

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[
        "date",
        "return_month",
        "permno",
        "me",
        "ret_exc_lead1m",
        "prediction"
    ]
).copy()

# Positive market equity is required for value weighting.

df = df[df["me"] > 0].copy()

# Check that each formation date maps to one return month.

month_mapping = df.groupby("date")["return_month"].nunique()

if (month_mapping > 1).any():
    raise ValueError(
        "A formation date maps to multiple return months."
    )

print(f"Valid observations: {len(df):,}")


# ============================================================
# 4. SORT STOCKS INTO TEN DECILES
# ============================================================

print("\nSorting stocks into ten deciles...")

# Sort predictions from lowest to highest.
# PERMNO provides deterministic tie-breaking.

df = df.sort_values(
    ["date", "prediction", "permno"]
).copy()

# Assign approximately 10% of stocks to each decile.

df["rank"] = (
    df.groupby("date")
    .cumcount()
)

df["number_of_stocks"] = (
    df.groupby("date")["permno"]
    .transform("size")
)

df["decile"] = (
    np.floor(
        df["rank"] * 10 / df["number_of_stocks"]
    ).astype(int) + 1
)

df["decile"] = df["decile"].clip(1, 10)

print("Decile sorting completed.")


# ============================================================
# 5. CALCULATE VALUE-WEIGHTED DECILE RETURNS
# ============================================================

print("\nCalculating value-weighted portfolio returns...")

df["weighted_return"] = (
    df["me"] * df["ret_exc_lead1m"]
)

portfolio_returns = (
    df.groupby(
        ["return_month", "decile"]
    )
    .agg(
        weighted_return_sum=(
            "weighted_return",
            "sum"
        ),
        market_equity_sum=(
            "me",
            "sum"
        ),
        stocks=(
            "permno",
            "count"
        )
    )
    .reset_index()
)

portfolio_returns["portfolio_return"] = (
    portfolio_returns["weighted_return_sum"]
    /
    portfolio_returns["market_equity_sum"]
)

# Check that all ten deciles exist each month.

decile_counts = (
    portfolio_returns.groupby("return_month")["decile"]
    .nunique()
)

if not (decile_counts == 10).all():
    raise ValueError(
        "Some months do not contain all ten deciles."
    )

# Convert to wide format.

decile_returns = (
    portfolio_returns.pivot(
        index="return_month",
        columns="decile",
        values="portfolio_return"
    )
)

decile_returns.columns = [
    f"decile_{int(col)}"
    for col in decile_returns.columns
]

decile_returns = decile_returns.reset_index()

decile_returns = decile_returns.rename(
    columns={
        "decile_1": "D1",
        "decile_2": "D2",
        "decile_3": "D3",
        "decile_4": "D4",
        "decile_5": "D5",
        "decile_6": "D6",
        "decile_7": "D7",
        "decile_8": "D8",
        "decile_9": "D9",
        "decile_10": "D10"
    }
)

decile_returns.to_csv(
    DECILE_OUTPUT,
    index=False
)

print(f"Saved decile returns: {DECILE_OUTPUT}")


# ============================================================
# 6. CONSTRUCT ELASTIC NET FACTOR
# ============================================================

print("\nConstructing Elastic Net factor...")

decile_returns["EN"] = (
    decile_returns["D10"]
    -
    decile_returns["D1"]
)

factor = decile_returns[
    ["return_month", "EN"]
].copy()

factor = factor.sort_values(
    "return_month"
)

factor.to_csv(
    FACTOR_OUTPUT,
    index=False
)

print(f"Saved Elastic Net factor: {FACTOR_OUTPUT}")


# ============================================================
# 7. SUMMARY
# ============================================================

print("\n" + "=" * 60)

print("ELASTIC NET FACTOR COMPLETED")

print("=" * 60)

print("\nNumber of months:", len(factor))

print(
    "First month:",
    factor["return_month"].min()
)

print(
    "Last month:",
    factor["return_month"].max()
)

print(
    "\nAverage monthly EN factor:",
    factor["EN"].mean()
)

print(
    "Monthly EN factor standard deviation:",
    factor["EN"].std()
)

print(
    "\nOutput files:"
)

print(DECILE_OUTPUT)

print(FACTOR_OUTPUT)
