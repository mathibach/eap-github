
import duckdb
from pathlib import Path

# ============================================================
# EMPIRICAL ASSET PRICING
# BUILD CORRECTED MASTER DATASET
# ============================================================

BASE = Path(__file__).parent

DATA_DIR = BASE / "data"
AUDIT_DIR = BASE / "audit_results"
OUTPUT_DIR = BASE / "processed"

OUTPUT_DIR.mkdir(exist_ok=True)

JKP_FILE = DATA_DIR / "jkpFactors_us.csv"
FF5_FILE = AUDIT_DIR / "ff5_cleaned.csv"

MASTER_PANEL = OUTPUT_DIR / "master_panel.parquet"
MODEL_SAMPLE = OUTPUT_DIR / "master_model_sample.parquet"

# ============================================================
# 1. CHECK FILES
# ============================================================

if not JKP_FILE.exists():
    raise FileNotFoundError(f"Missing file: {JKP_FILE}")

if not FF5_FILE.exists():
    raise FileNotFoundError(f"Missing file: {FF5_FILE}")

print("Starting corrected master dataset construction...")

# ============================================================
# 2. CONNECT TO DUCKDB
# ============================================================

con = duckdb.connect(
    str(OUTPUT_DIR / "master_build.duckdb")
)

con.execute("SET threads TO 4")

jkp_path = JKP_FILE.as_posix().replace("'", "''")
ff5_path = FF5_FILE.as_posix().replace("'", "''")

# ============================================================
# 3. LOAD JKP DATA
# ============================================================

print("Loading JKP data...")

con.execute(f"""
CREATE OR REPLACE VIEW jkp_raw AS

SELECT

    TRY_CAST(TRIM("date") AS DATE) AS formation_date,

    NULLIF(TRIM(permno), '') AS permno,

    NULLIF(TRIM(gvkey), '') AS gvkey,

    NULLIF(TRIM(iid), '') AS iid,

    TRY_CAST(me AS DOUBLE) AS me,

    TRY_CAST(be_me AS DOUBLE) AS be_me,

    TRY_CAST(ope_be AS DOUBLE) AS ope_be,

    TRY_CAST(at_gr1 AS DOUBLE) AS at_gr1,

    TRY_CAST(ret_exc_lead1m AS DOUBLE)
        AS ret_exc_lead1m

FROM read_csv(
    '{jkp_path}',
    header = true,
    all_varchar = true
)
""")

# ============================================================
# 4. PREPARE MONTHLY STOCK OBSERVATIONS
# ============================================================

print("Preparing monthly stock observations...")

con.execute("""
CREATE OR REPLACE VIEW jkp_valid AS

SELECT

    formation_date,

    CAST(
        DATE_TRUNC('month', formation_date)
        AS DATE
    ) AS formation_month,

    CAST(
        DATE_TRUNC(
            'month',
            formation_date + INTERVAL '1 month'
        )
        AS DATE
    ) AS return_month,

    permno,

    gvkey,

    iid,

    me,

    be_me,

    ope_be,

    at_gr1,

    ret_exc_lead1m

FROM jkp_raw

WHERE formation_date IS NOT NULL

  AND permno IS NOT NULL

  AND me IS NOT NULL

  AND me > 0
""")

# ============================================================
# 5. CHECK MONTHLY IDENTIFIERS
# ============================================================

print("Checking monthly stock identifiers...")

duplicate_count = con.execute("""
SELECT COUNT(*)
FROM (
    SELECT formation_month, permno

    FROM jkp_valid

    GROUP BY formation_month, permno

    HAVING COUNT(*) > 1
)
""").fetchone()[0]

print("Duplicate month-PERMNO groups:", duplicate_count)

if duplicate_count > 0:

    duplicate_file = (
        OUTPUT_DIR / "unresolved_month_permno_duplicates.csv"
    )

    con.execute(f"""
    COPY (
        SELECT
            formation_month,
            permno,
            COUNT(*) AS observations,
            MIN(formation_date) AS first_date,
            MAX(formation_date) AS last_date,
            STRING_AGG(DISTINCT gvkey, ',') AS gvkeys,
            STRING_AGG(DISTINCT iid, ',') AS iids

        FROM jkp_valid

        GROUP BY formation_month, permno

        HAVING COUNT(*) > 1

    ) TO '{duplicate_file.as_posix()}'
    (HEADER, DELIMITER ',')
    """)

    raise ValueError(
        "Multiple observations per PERMNO-month found. "
        "Inspect unresolved_month_permno_duplicates.csv."
    )

# ============================================================
# 6. LOAD FF5 DATA
# ============================================================

print("Loading FF5 data...")

con.execute(f"""
CREATE OR REPLACE VIEW ff5_raw AS

SELECT

    CAST(
        DATE_TRUNC('month', TRY_CAST(date AS DATE))
        AS DATE
    ) AS return_month,

    TRY_CAST("Mkt-RF" AS DOUBLE) AS mkt_rf,

    TRY_CAST(SMB AS DOUBLE) AS smb,

    TRY_CAST(HML AS DOUBLE) AS hml,

    TRY_CAST(RMW AS DOUBLE) AS rmw,

    TRY_CAST(CMA AS DOUBLE) AS cma,

    TRY_CAST(RF AS DOUBLE) AS rf

FROM read_csv(
    '{ff5_path}',
    header = true,
    all_varchar = true
)
""")

# ============================================================
# 7. CHECK FF5 DATA
# ============================================================

ff5_duplicates = con.execute("""
SELECT COUNT(*)
FROM (
    SELECT return_month

    FROM ff5_raw

    GROUP BY return_month

    HAVING COUNT(*) > 1
)
""").fetchone()[0]

if ff5_duplicates > 0:
    raise ValueError("Duplicate months found in FF5 data.")

ff5_missing = con.execute("""
SELECT COUNT(*)
FROM ff5_raw
WHERE return_month IS NULL
   OR mkt_rf IS NULL
   OR smb IS NULL
   OR hml IS NULL
   OR rmw IS NULL
   OR cma IS NULL
   OR rf IS NULL
""").fetchone()[0]

if ff5_missing > 0:
    raise ValueError(
        f"{ff5_missing} incomplete FF5 observations found."
    )

# ============================================================
# 8. MERGE JKP AND FF5
# ============================================================

print("Merging JKP and FF5...")

con.execute("""
CREATE OR REPLACE VIEW master_merged AS

SELECT

    j.formation_date,

    j.formation_month,

    j.return_month,

    j.permno,

    j.gvkey,

    j.iid,

    j.me,

    j.be_me,

    j.ope_be,

    j.at_gr1,

    j.ret_exc_lead1m,

    f.mkt_rf,

    f.smb,

    f.hml,

    f.rmw,

    f.cma,

    f.rf

FROM jkp_valid j

INNER JOIN ff5_raw f

    ON j.return_month = f.return_month
""")

# ============================================================
# 9. CREATE MASTER PANEL
# ============================================================

print("Saving master panel...")

con.execute(f"""
COPY (
    SELECT *
    FROM master_merged
    ORDER BY formation_month, permno

) TO '{MASTER_PANEL.as_posix()}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

# ============================================================
# 10. CREATE COMPLETE MODEL SAMPLE
# ============================================================

print("Creating complete model sample...")

con.execute(f"""
COPY (

    SELECT *

    FROM master_merged

    WHERE me > 0

      AND be_me IS NOT NULL

      AND ope_be IS NOT NULL

      AND at_gr1 IS NOT NULL

      AND ret_exc_lead1m IS NOT NULL

      AND mkt_rf IS NOT NULL

      AND smb IS NOT NULL

      AND hml IS NOT NULL

      AND rmw IS NOT NULL

      AND cma IS NOT NULL

      AND rf IS NOT NULL

    ORDER BY formation_month, permno

) TO '{MODEL_SAMPLE.as_posix()}'
(FORMAT PARQUET, COMPRESSION ZSTD)
""")

# ============================================================
# 11. CREATE MASTER SUMMARY
# ============================================================

print("Creating master summary...")

master_summary = con.execute("""
SELECT

    COUNT(*) AS total_observations,

    COUNT(DISTINCT permno) AS unique_permnos,

    COUNT(DISTINCT formation_month) AS formation_months,

    MIN(formation_date) AS first_formation_date,

    MAX(formation_date) AS last_formation_date,

    MIN(formation_month) AS first_formation_month,

    MAX(formation_month) AS last_formation_month,

    MIN(return_month) AS first_return_month,

    MAX(return_month) AS last_return_month,

    COUNT(*) FILTER (
        WHERE be_me IS NULL
    ) AS missing_be_me,

    COUNT(*) FILTER (
        WHERE ope_be IS NULL
    ) AS missing_ope_be,

    COUNT(*) FILTER (
        WHERE at_gr1 IS NULL
    ) AS missing_at_gr1,

    COUNT(*) FILTER (
        WHERE ret_exc_lead1m IS NULL
    ) AS missing_future_returns

FROM master_merged
""").df()

master_summary.to_csv(
    OUTPUT_DIR / "master_summary.csv",
    index=False
)

# ============================================================
# 12. CREATE MODEL SUMMARY
# ============================================================

model_summary = con.execute("""
SELECT

    COUNT(*) AS model_observations,

    COUNT(DISTINCT permno) AS unique_permnos,

    COUNT(DISTINCT formation_month) AS formation_months,

    MIN(formation_date) AS first_formation_date,

    MAX(formation_date) AS last_formation_date,

    MIN(formation_month) AS first_formation_month,

    MAX(formation_month) AS last_formation_month

FROM read_parquet(?)
""", [str(MODEL_SAMPLE)]).df()

model_summary.to_csv(
    OUTPUT_DIR / "model_sample_summary.csv",
    index=False
)

# ============================================================
# 13. MONTHLY COVERAGE
# ============================================================

print("Checking monthly coverage...")

coverage = con.execute("""
WITH master AS (

    SELECT
        formation_month,
        COUNT(*) AS master_observations

    FROM master_merged

    GROUP BY formation_month

),

model AS (

    SELECT
        formation_month,
        COUNT(*) AS model_observations

    FROM read_parquet(?)

    GROUP BY formation_month

)

SELECT

    m.formation_month,

    m.master_observations,

    COALESCE(s.model_observations, 0)
        AS model_observations,

    m.master_observations
        - COALESCE(s.model_observations, 0)
        AS excluded_observations

FROM master m

LEFT JOIN model s

    ON m.formation_month = s.formation_month

ORDER BY m.formation_month

""", [str(MODEL_SAMPLE)]).df()

coverage.to_csv(
    OUTPUT_DIR / "monthly_coverage.csv",
    index=False
)

# ============================================================
# 14. FINISH
# ============================================================

print("\n" + "=" * 65)
print("CORRECTED MASTER DATASET COMPLETED")
print("=" * 65)

print("\nMASTER PANEL:")
print(master_summary.to_string(index=False))

print("\nMODEL SAMPLE:")
print(model_summary.to_string(index=False))

print("\nMONTHLY COVERAGE:")
print("Months:", len(coverage))
print(
    "Months with no model observations:",
    int((coverage["model_observations"] == 0).sum())
)

print("\nFILES CREATED:")
print(MASTER_PANEL)
print(MODEL_SAMPLE)
print(OUTPUT_DIR / "master_summary.csv")
print(OUTPUT_DIR / "model_sample_summary.csv")
print(OUTPUT_DIR / "monthly_coverage.csv")

con.close()
