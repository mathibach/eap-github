
import duckdb
from pathlib import Path

BASE = Path(__file__).parent
JKP = BASE / "data" / "jkpFactors_us.csv"
OUT = BASE / "audit_results"

OUT.mkdir(exist_ok=True)

con = duckdb.connect()

# Read all identifiers as text
con.execute(f"""
CREATE VIEW jkp AS
SELECT
    TRY_CAST(date AS DATE) AS date,
    NULLIF(TRIM(permno), '') AS permno,
    NULLIF(TRIM(gvkey), '') AS gvkey,
    NULLIF(TRIM(iid), '') AS iid
FROM read_csv(
    '{JKP.as_posix()}',
    header=true,
    all_varchar=true
)
""")

# --------------------------------------------------
# 1. Duplicate date + GVKEY + IID
# --------------------------------------------------

con.execute("""
COPY (
    SELECT
        date,
        gvkey,
        iid,
        COUNT(*) AS observations,
        COUNT(DISTINCT permno) AS distinct_permno,
        STRING_AGG(DISTINCT permno, ',') AS permnos
    FROM jkp
    WHERE date IS NOT NULL
      AND gvkey IS NOT NULL
      AND iid IS NOT NULL
    GROUP BY date, gvkey, iid
    HAVING COUNT(*) > 1
) TO 'audit_results/duplicate_groups.csv'
(HEADER, DELIMITER ',')
""")

# --------------------------------------------------
# 2. Exact duplicate four-key combinations
# --------------------------------------------------

con.execute("""
COPY (
    SELECT
        date,
        permno,
        gvkey,
        iid,
        COUNT(*) AS observations
    FROM jkp
    WHERE date IS NOT NULL
    GROUP BY date, permno, gvkey, iid
    HAVING COUNT(*) > 1
) TO 'audit_results/exact_duplicate_groups.csv'
(HEADER, DELIMITER ',')
""")

# --------------------------------------------------
# 3. Non-month-end dates
# --------------------------------------------------

con.execute("""
COPY (
    SELECT
        date,
        permno,
        gvkey,
        iid,
        EXTRACT(DAY FROM date) AS day_of_month
    FROM jkp
    WHERE date IS NOT NULL
      AND EXTRACT(DAY FROM date) < 26
) TO 'audit_results/non_month_end_dates.csv'
(HEADER, DELIMITER ',')
""")

# --------------------------------------------------
# 4. Summary
# --------------------------------------------------

summary = con.execute("""
SELECT
    COUNT(*) AS total_rows,

    COUNT(DISTINCT date) AS distinct_dates,

    COUNT(*) FILTER (
        WHERE EXTRACT(DAY FROM date) < 26
    ) AS non_month_end_rows,

    COUNT(*) FILTER (
        WHERE permno IS NULL
    ) AS missing_permno,

    COUNT(*) FILTER (
        WHERE gvkey IS NULL
    ) AS missing_gvkey

FROM jkp
""").df()

summary.to_csv(
    OUT / "duplicate_audit_summary.csv",
    index=False
)

print("\nDuplicate audit completed.")

print(summary)

print("\nFiles saved in:")
print(OUT.resolve())

con.close()
