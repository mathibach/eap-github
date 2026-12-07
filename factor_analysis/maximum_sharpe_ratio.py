
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# MAXIMUM SHARPE RATIO
# ============================================================

BASE = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE / "factor_analysis" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# INPUT FILES
# ============================================================

BASE = Path(__file__).resolve().parents[1]

OUTPUT_DIR = BASE / "factor_analysis" / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EN_NN_FILE = BASE / "results" / "factor_comparison.csv"

FF5_FILE = BASE / "audit_results" / "ff5_cleaned.csv"

if not EN_NN_FILE.exists():
    raise FileNotFoundError(EN_NN_FILE)

if not FF5_FILE.exists():
    raise FileNotFoundError(FF5_FILE)

print("EN/NN file:", EN_NN_FILE)
print("FF5 file:", FF5_FILE)


# ============================================================
# LOAD DATA
# ============================================================

ml = pd.read_csv(EN_NN_FILE)
ff5 = pd.read_csv(FF5_FILE)

ml["date"] = pd.to_datetime(
    ml["return_month"]
).dt.to_period("M")

ff5["date"] = pd.to_datetime(
    ff5["date"]
).dt.to_period("M")


# ============================================================
# VALIDATE DATA
# ============================================================

FF5_FACTORS = [
    "Mkt-RF",
    "SMB",
    "HML",
    "RMW",
    "CMA"
]

ML_FACTORS = [
    "EN",
    "NN"
]

required_ml = ["date"] + ML_FACTORS
required_ff5 = ["date"] + FF5_FACTORS

for column in required_ml:
    if column not in ml.columns:
        raise ValueError(f"Missing column in ML data: {column}")

for column in required_ff5:
    if column not in ff5.columns:
        raise ValueError(f"Missing column in FF5 data: {column}")

if ml["date"].duplicated().any():
    raise ValueError("Duplicate dates in ML factor data.")

if ff5["date"].duplicated().any():
    raise ValueError("Duplicate dates in FF5 data.")


# ============================================================
# MERGE FACTORS
# ============================================================

data = pd.merge(
    ml[required_ml],
    ff5[required_ff5],
    on="date",
    how="inner",
    validate="one_to_one"
)

data = data.sort_values("date").reset_index(drop=True)

if data[FF5_FACTORS + ML_FACTORS].isna().any().any():
    raise ValueError("Missing factor observations after merge.")

if len(data) != len(ml):
    raise ValueError(
        f"Date mismatch: ML has {len(ml)} observations, "
        f"merged data has {len(data)}."
    )


# ============================================================
# DEFINE MODELS
# ============================================================

MODELS = {

    "FF5": [
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA"
    ],

    "FF5 + EN": [
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "EN"
    ],

    "FF5 + NN": [
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "NN"
    ],

    "FF5 + EN + NN": [
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "EN",
        "NN"
    ]
}


# ============================================================
# CALCULATE MAXIMUM SHARPE RATIO
# ============================================================

results = []

for model_name, factors in MODELS.items():

    returns = data[factors].to_numpy(dtype=float)

    # Mean monthly returns
    mu = returns.mean(axis=0)

    # Monthly covariance matrix
    covariance = np.cov(
        returns,
        rowvar=False,
        ddof=1
    )

    # Check numerical stability
    condition_number = np.linalg.cond(covariance)

    if not np.isfinite(condition_number):
        raise ValueError(
            f"Invalid covariance matrix for {model_name}"
        )

    if condition_number > 1e12:
        raise ValueError(
            f"Covariance matrix is nearly singular for {model_name}. "
            f"Condition number: {condition_number}"
        )

    # Maximum squared Sharpe ratio
    weights = np.linalg.solve(covariance, mu)

    sr_squared_monthly = float(mu @ weights)

    if sr_squared_monthly < -1e-10:
        raise ValueError(
            f"Negative maximum SR squared for {model_name}"
        )

    sr_squared_monthly = max(0.0, sr_squared_monthly)

    # Annualization
    sr_squared_annual = 12 * sr_squared_monthly

    sr_annual = np.sqrt(sr_squared_annual)

    results.append({

        "Model": model_name,

        "Factors": len(factors),

        "Maximum_SR": sr_annual,

        "Maximum_SR_squared": sr_squared_annual,

        "Monthly_SR": np.sqrt(sr_squared_monthly),

        "Observations": len(data),

        "Start": str(data["date"].min()),

        "End": str(data["date"].max())

    })


# ============================================================
# CALCULATE IMPROVEMENT RELATIVE TO FF5
# ============================================================

results = pd.DataFrame(results)

baseline = results.loc[
    results["Model"] == "FF5",
    "Maximum_SR_squared"
].iloc[0]

results["Delta_SR_squared_vs_FF5"] = (
    results["Maximum_SR_squared"] - baseline
)


# ============================================================
# SAVE RESULTS
# ============================================================

output_file = OUTPUT_DIR / "maximum_sharpe_ratio.csv"

results.to_csv(
    output_file,
    index=False
)

data.to_csv(
    OUTPUT_DIR / "factor_returns_used.csv",
    index=False
)


# ============================================================
# PRINT RESULTS
# ============================================================

print("\n==========================================")
print("MAXIMUM SHARPE RATIO RESULTS")
print("==========================================")

print(
    results.round(4).to_string(index=False)
)

print("\nObservations:", len(data))
print("Start:", data["date"].min())
print("End:", data["date"].max())

print("\nResults saved to:")
print(output_file)

print("\nAnalysis completed successfully.")
