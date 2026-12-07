
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parent

EN_FILE = BASE / "elastic_net" / "elastic_net_factor.csv"

NN_FILE = BASE / "neural_network" / "neural_network_factor.csv"

OUTPUT_DIR = BASE / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

COMPARISON_FILE = OUTPUT_DIR / "factor_comparison.csv"

SUMMARY_FILE = OUTPUT_DIR / "factor_comparison_summary.csv"

FIGURE_FILE = OUTPUT_DIR / "cumulative_factor_returns.png"


# ============================================================
# 2. LOAD FACTORS
# ============================================================

print("Loading factor data...")

en = pd.read_csv(
    EN_FILE,
    parse_dates=["return_month"]
)

nn = pd.read_csv(
    NN_FILE,
    parse_dates=["return_month"]
)


# ============================================================
# 3. CHECK DATA
# ============================================================

if en["return_month"].duplicated().any():
    raise ValueError("Duplicate dates in Elastic Net factor.")

if nn["return_month"].duplicated().any():
    raise ValueError("Duplicate dates in Neural Network factor.")

if en[["return_month", "EN"]].isna().any().any():
    raise ValueError("Missing values in Elastic Net factor.")

if nn[["return_month", "NN"]].isna().any().any():
    raise ValueError("Missing values in Neural Network factor.")


# ============================================================
# 4. MERGE FACTORS
# ============================================================

df = pd.merge(
    en,
    nn,
    on="return_month",
    how="inner",
    validate="one_to_one"
)

df = df.sort_values("return_month").reset_index(drop=True)

if len(df) != len(en) or len(df) != len(nn):
    raise ValueError(
        "The two factors do not have identical dates."
    )

if len(df) != 431:
    print(
        f"WARNING: Expected 431 months, found {len(df)}."
    )

print(f"Matched observations: {len(df)}")

# Save monthly factor returns.

df.to_csv(
    COMPARISON_FILE,
    index=False
)


# ============================================================
# 5. DESCRIPTIVE STATISTICS
# ============================================================

print("\nCalculating descriptive statistics...")

summary = []

for factor in ["EN", "NN"]:

    returns = df[factor]

    mean = returns.mean()

    std = returns.std()

    sharpe = mean / std * np.sqrt(12)

    cumulative_return = (
        np.prod(1 + returns) - 1
    )

    summary.append({

        "Factor": factor,

        "Mean_monthly": mean,

        "Std_monthly": std,

        "Mean_annualized": mean * 12,

        "Volatility_annualized": std * np.sqrt(12),

        "Sharpe_ratio": sharpe,

        "Cumulative_return": cumulative_return,

        "Best_month": returns.max(),

        "Worst_month": returns.min()

    })

summary = pd.DataFrame(summary)

summary.to_csv(
    SUMMARY_FILE,
    index=False
)

print("\nDescriptive statistics:")

print(summary.to_string(index=False))


# ============================================================
# 6. CORRELATION
# ============================================================

correlation = df[["EN", "NN"]].corr().iloc[0, 1]

print("\nCorrelation between EN and NN:")

print(f"{correlation:.4f}")


# ============================================================
# 7. CUMULATIVE RETURNS
# ============================================================

print("\nCreating cumulative return figure...")

df["EN_cumulative"] = (
    (1 + df["EN"]).cumprod()
)

df["NN_cumulative"] = (
    (1 + df["NN"]).cumprod()
)

plt.figure(figsize=(12, 6))

plt.plot(
    df["return_month"],
    df["EN_cumulative"],
    label="Elastic Net",
    linewidth=1.5
)

plt.plot(
    df["return_month"],
    df["NN_cumulative"],
    label="Neural Network",
    linewidth=1.5
)

plt.title("Cumulative Returns: Elastic Net vs Neural Network")

plt.xlabel("Date")

plt.ylabel("Growth of $1")

plt.legend()

plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    FIGURE_FILE,
    dpi=300
)

plt.close()


# ============================================================
# 8. FINISH
# ============================================================

print("\n" + "=" * 60)

print("FACTOR COMPARISON COMPLETED")

print("=" * 60)

print("\nCorrelation:", round(correlation, 4))

print("\nFiles created:")

print(COMPARISON_FILE)

print(SUMMARY_FILE)

print(FIGURE_FILE)
