
import pandas as pd
from pathlib import Path


# ============================================================
# SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

JKP_FILE = BASE / "data" / "jkpFactors_us.csv"

PERMNOS = [
    21429,
    75733,
    85759,
    44813,
    11552,
    77516
]

COLUMNS = [
    "permno",
    "date",
    "market_equity",
    "be_me",
    "ope_be",
    "ope_bel1",
    "at_gr1"
]


# ============================================================
# CHECK FILE
# ============================================================

if not JKP_FILE.exists():
    raise FileNotFoundError(JKP_FILE)


# ============================================================
# READ RELEVANT OBSERVATIONS
# ============================================================

print("Scanning original JKP dataset...")

results = []

for chunk_number, chunk in enumerate(
    pd.read_csv(
        JKP_FILE,
        usecols=COLUMNS,
        chunksize=200_000,
        low_memory=False
    )
):

    chunk["permno"] = pd.to_numeric(
        chunk["permno"],
        errors="coerce"
    )

    selected = chunk[
        chunk["permno"].isin(PERMNOS)
    ]

    if not selected.empty:
        results.append(selected)

    if chunk_number % 5 == 0:
        print(f"Processed chunk {chunk_number + 1}...")


# ============================================================
# COMBINE RESULTS
# ============================================================

if not results:
    raise ValueError("No matching PERMNOs found.")

df = pd.concat(results, ignore_index=True)

df = df.sort_values(["permno", "date"])


# ============================================================
# DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 80)
print("ORIGINAL JKP OBSERVATIONS")
print("=" * 80)

print(df.to_string(index=False))


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 80)
print("SUMMARY BY PERMNO")
print("=" * 80)

summary = df.groupby("permno")[
    ["market_equity", "be_me", "ope_be", "ope_bel1", "at_gr1"]
].agg(
    ["count", "min", "median", "max"]
)

print(summary.to_string())


# ============================================================
# SAVE RESULTS
# ============================================================

output = BASE / "factor_analysis" / "results"

output.mkdir(parents=True, exist_ok=True)

output_file = output / "jkp_extreme_observations.csv"

df.to_csv(output_file, index=False)

print("\nSaved:", output_file)

print("\nInspection completed.")
