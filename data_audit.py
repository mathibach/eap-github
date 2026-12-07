
import pandas as pd
import numpy as np
from pathlib import Path
import re

# ============================================================
# EMPIRICAL ASSET PRICING - DATA AUDIT
# ============================================================

BASE = Path(__file__).parent
DATA = BASE / "data"
OUT = BASE / "audit_results"

OUT.mkdir(exist_ok=True)

JKP_FILE = DATA / "jkpFactors_us.csv"
FF5_FILE = DATA / "ff5_monthly.csv"

CHUNK_SIZE = 250_000

JKP_COLS = [
    "date",
    "permno",
    "gvkey",
    "iid",
    "me",
    "be_me",
    "ope_be",
    "at_gr1",
    "ret_exc_lead1m"
]

NUMERIC_COLS = [
    "me",
    "be_me",
    "ope_be",
    "at_gr1",
    "ret_exc_lead1m"
]

# ============================================================
# 1. CHECK FILES
# ============================================================

if not JKP_FILE.exists():
    raise FileNotFoundError(f"Cannot find: {JKP_FILE}")

if not FF5_FILE.exists():
    raise FileNotFoundError(f"Cannot find: {FF5_FILE}")

print("=" * 65)
print("EMPIRICAL ASSET PRICING - DATA AUDIT")
print("=" * 65)


# ============================================================
# 2. INITIALIZE JKP AUDIT
# ============================================================

total_rows = 0

missing_counts = {c: 0 for c in JKP_COLS}
valid_counts = {c: 0 for c in JKP_COLS}

date_min = None
date_max = None

year_counts = {}
month_counts = {}
date_day_counts = {}

permno_count = 0
gvkey_count = 0
iid_count = 0

zero_me = 0
negative_me = 0

complete_inputs = 0
complete_prediction = 0

duplicate_four_keys = 0
duplicate_three_keys = 0

monthly_observations = {}

numeric_samples = {c: [] for c in NUMERIC_COLS}

sample_rows = []

# ============================================================
# 3. READ JKP IN CHUNKS
# ============================================================

print("\nStarting JKP audit...")
print("This may take several minutes.\n")

reader = pd.read_csv(
    JKP_FILE,
    usecols=JKP_COLS,
    chunksize=CHUNK_SIZE,
    dtype={
        "permno": "string",
        "gvkey": "string",
        "iid": "string",
        "be_me": "string"
    },
    low_memory=False
)

for chunk_number, df in enumerate(reader, start=1):

    total_rows += len(df)

    # --------------------------------------------------------
    # Convert dates
    # --------------------------------------------------------

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    # --------------------------------------------------------
    # Convert numeric variables
    # --------------------------------------------------------

    for col in NUMERIC_COLS:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # --------------------------------------------------------
    # Missing values
    # --------------------------------------------------------

    for col in JKP_COLS:

        missing_counts[col] += int(df[col].isna().sum())

        valid_counts[col] += int(df[col].notna().sum())

    # --------------------------------------------------------
    # Date coverage
    # --------------------------------------------------------

    valid_dates = df["date"].dropna()

    if len(valid_dates):

        chunk_min = valid_dates.min()
        chunk_max = valid_dates.max()

        date_min = (
            chunk_min if date_min is None
            else min(date_min, chunk_min)
        )

        date_max = (
            chunk_max if date_max is None
            else max(date_max, chunk_max)
        )

        for year, count in valid_dates.dt.year.value_counts().items():

            year_counts[int(year)] = (
                year_counts.get(int(year), 0) + int(count)
            )

        month_values = (
            valid_dates.dt.to_period("M").astype(str)
        )

        for month, count in month_values.value_counts().items():

            month_counts[month] = (
                month_counts.get(month, 0) + int(count)
            )

        for day, count in valid_dates.dt.day.value_counts().items():

            date_day_counts[int(day)] = (
                date_day_counts.get(int(day), 0) + int(count)
            )

    # --------------------------------------------------------
    # Identifier coverage
    # --------------------------------------------------------

    permno_count += int(df["permno"].notna().sum())
    gvkey_count += int(df["gvkey"].notna().sum())
    iid_count += int(df["iid"].notna().sum())

    # --------------------------------------------------------
    # Market equity checks
    # --------------------------------------------------------

    zero_me += int((df["me"] == 0).sum())
    negative_me += int((df["me"] < 0).sum())

    # --------------------------------------------------------
    # Complete observations
    # --------------------------------------------------------

    complete_inputs += int(
        df[
            [
                "date",
                "me",
                "be_me",
                "ope_be",
                "at_gr1"
            ]
        ].notna().all(axis=1).sum()
    )

    complete_prediction += int(
        df[
            [
                "date",
                "me",
                "be_me",
                "ope_be",
                "at_gr1",
                "ret_exc_lead1m"
            ]
        ].notna().all(axis=1).sum()
    )

    # --------------------------------------------------------
    # Duplicate checks within current chunk
    # --------------------------------------------------------

    duplicate_four_keys += int(
        df.duplicated(
            ["date", "permno", "gvkey", "iid"]
        ).sum()
    )

    duplicate_three_keys += int(
        df.duplicated(
            ["date", "gvkey", "iid"]
        ).sum()
    )

    # --------------------------------------------------------
    # Monthly observations
    # --------------------------------------------------------

    valid_id = df[
        df["date"].notna()
        & df["gvkey"].notna()
    ].copy()

    valid_id["month"] = (
        valid_id["date"].dt.to_period("M").astype(str)
    )

    monthly_counts = (
        valid_id.groupby("month").size()
    )

    for month, count in monthly_counts.items():

        monthly_observations[month] = (
            monthly_observations.get(month, 0)
            + int(count)
        )

    # --------------------------------------------------------
    # Small sample for inspection
    # --------------------------------------------------------

    if len(sample_rows) < 5000:

        remaining = 5000 - len(sample_rows)

        sample_rows.extend(
            df.head(remaining).to_dict("records")
        )

    # --------------------------------------------------------
    # Random samples for distributions
    # --------------------------------------------------------

    for col in NUMERIC_COLS:

        values = df[col].dropna()

        if len(values):

            sample_size = min(500, len(values))

            numeric_samples[col].extend(
                values.sample(
                    sample_size,
                    random_state=42
                ).tolist()
            )

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if chunk_number % 5 == 0:

        print(
            f"Processed {total_rows:,} observations..."
        )

print("\nJKP audit completed.")

# ============================================================
# 4. SAVE JKP SUMMARY
# ============================================================

jkp_summary = {

    "Total observations": total_rows,

    "Date start": str(date_min),

    "Date end": str(date_max),

    "PERMNO available": permno_count,

    "GVKEY available": gvkey_count,

    "IID available": iid_count,

    "Zero ME": zero_me,

    "Negative ME": negative_me,

    "Complete four-input observations": complete_inputs,

    "Complete prediction observations": complete_prediction,

    "Duplicate date-permno-gvkey-iid within chunks":
        duplicate_four_keys,

    "Duplicate date-gvkey-iid within chunks":
        duplicate_three_keys
}

pd.Series(jkp_summary).to_csv(
    OUT / "jkp_summary.csv"
)

# ============================================================
# 5. SAVE MISSING VALUES
# ============================================================

missing_report = pd.DataFrame({

    "Variable": JKP_COLS,

    "Missing": [
        missing_counts[c] for c in JKP_COLS
    ],

    "Available": [
        valid_counts[c] for c in JKP_COLS
    ],

    "Missing_pct": [
        100 * missing_counts[c] / total_rows
        for c in JKP_COLS
    ]

})

missing_report.to_csv(
    OUT / "jkp_missing_values.csv",
    index=False
)

# ============================================================
# 6. SAVE DATE REPORTS
# ============================================================

pd.Series(year_counts).sort_index().to_csv(
    OUT / "jkp_year_counts.csv"
)

pd.Series(month_counts).sort_index().to_csv(
    OUT / "jkp_month_counts.csv"
)

pd.Series(date_day_counts).sort_index().to_csv(
    OUT / "jkp_date_days.csv"
)

pd.Series(monthly_observations).sort_index().to_csv(
    OUT / "jkp_monthly_observations.csv"
)

# ============================================================
# 7. SAVE DISTRIBUTIONS
# ============================================================

quantile_rows = []

for col, values in numeric_samples.items():

    if len(values):

        s = pd.Series(values)

        quantile_rows.append({

            "Variable": col,

            "Mean": s.mean(),

            "Std": s.std(),

            "P1": s.quantile(0.01),

            "P5": s.quantile(0.05),

            "Median": s.median(),

            "P95": s.quantile(0.95),

            "P99": s.quantile(0.99),

            "Min": s.min(),

            "Max": s.max()

        })

pd.DataFrame(quantile_rows).to_csv(
    OUT / "jkp_distributions_sample.csv",
    index=False
)

# ============================================================
# 8. SAVE SAMPLE
# ============================================================

pd.DataFrame(sample_rows).to_csv(
    OUT / "jkp_sample_5000.csv",
    index=False
)

# ============================================================
# 9. FF5 FILE READER
# ============================================================

print("\nStarting FF5 audit...")

def read_ff5_file(path):

    """
    Reads Kenneth French CSV files with introductory text,
    monthly factor data and possible footer information.
    """

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:

        lines = f.readlines()

    # Find the actual monthly header.
    # We look for a line containing Mkt-RF, SMB, HML, RMW, CMA and RF.

    header_index = None

    for i, line in enumerate(lines):

        normalized = line.lower()

        if all(
            factor.lower() in normalized
            for factor in [
                "mkt-rf",
                "smb",
                "hml",
                "rmw",
                "cma",
                "rf"
            ]
        ):

            header_index = i
            break

    if header_index is None:

        raise ValueError(
            "Could not find FF5 header. "
            "Expected Mkt-RF, SMB, HML, RMW, CMA and RF."
        )

    print(
        f"FF5 header found on line {header_index + 1}"
    )

    # Read from actual header
    data = pd.read_csv(
        path,
        skiprows=header_index,
        encoding="utf-8-sig",
        skipinitialspace=True,
        dtype=str,
        on_bad_lines="skip"
    )

    # Clean column names
    data.columns = [
        str(c).strip().replace("\ufeff", "")
        for c in data.columns
    ]

    # Identify date column
    date_col = data.columns[0]

    # Remove empty rows
    data = data.dropna(how="all")

    # Remove footer rows and non-monthly observations
    data[date_col] = (
        data[date_col]
        .astype(str)
        .str.strip()
    )

    # Monthly dates should have six digits: YYYYMM
    valid_month = data[date_col].str.fullmatch(
        r"\d{6}"
    )

    data = data[valid_month].copy()

    # Convert dates
    data["date"] = pd.to_datetime(
        data[date_col],
        format="%Y%m",
        errors="coerce"
    )

    # Convert factor columns
    factor_cols = [
        "Mkt-RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "RF"
    ]

    for col in factor_cols:

        if col not in data.columns:

            raise ValueError(
                f"Missing FF5 column: {col}. "
                f"Found columns: {data.columns.tolist()}"
            )

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=["date"] + factor_cols
    )

    data = data[
        ["date"] + factor_cols
    ].copy()

    # Convert percentages to decimal returns
    data[factor_cols] = (
        data[factor_cols] / 100
    )

    return data


ff5 = read_ff5_file(FF5_FILE)

# ============================================================
# 10. FF5 QUALITY CHECKS
# ============================================================

ff5_summary = {

    "Rows": len(ff5),

    "Columns": ", ".join(ff5.columns),

    "Date start": str(ff5["date"].min()),

    "Date end": str(ff5["date"].max()),

    "Duplicate dates": int(
        ff5["date"].duplicated().sum()
    ),

    "Missing values": int(
        ff5.isna().sum().sum()
    ),

    "Mkt-RF mean": ff5["Mkt-RF"].mean(),

    "Mkt-RF std": ff5["Mkt-RF"].std(),

    "RF mean": ff5["RF"].mean()

}

pd.Series(ff5_summary).to_csv(
    OUT / "ff5_summary.csv"
)

ff5.head(100).to_csv(
    OUT / "ff5_first_100_rows.csv",
    index=False
)

ff5.to_csv(
    OUT / "ff5_cleaned.csv",
    index=False
)

# ============================================================
# 11. CHECK DATE OVERLAP
# ============================================================

jkp_months = set(month_counts.keys())

ff5_months = set(
    ff5["date"].dt.to_period("M").astype(str)
)

overlap = jkp_months.intersection(ff5_months)

date_overlap_summary = {

    "JKP months": len(jkp_months),

    "FF5 months": len(ff5_months),

    "Overlapping months": len(overlap),

    "First overlapping month":
        min(overlap) if overlap else None,

    "Last overlapping month":
        max(overlap) if overlap else None,

    "JKP months without FF5":
        len(jkp_months - ff5_months),

    "FF5 months without JKP":
        len(ff5_months - jkp_months)

}

pd.Series(date_overlap_summary).to_csv(
    OUT / "date_overlap_summary.csv"
)

# ============================================================
# 12. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("DATA AUDIT COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nJKP SUMMARY:")
print(pd.Series(jkp_summary))

print("\nFF5 SUMMARY:")
print(pd.Series(ff5_summary))

print("\nDATE OVERLAP:")
print(pd.Series(date_overlap_summary))

print("\nAll reports saved to:")
print(OUT.resolve())

print("\nFiles created:")

for file in sorted(OUT.iterdir()):

    print(" -", file.name)
