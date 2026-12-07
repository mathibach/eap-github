
from pathlib import Path

import duckdb
import pandas as pd


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

MASTER_FILE = BASE / "processed" / "master_panel.parquet"

EN_FILE = BASE / "elastic_net" / "elastic_net_predictions.csv"

NN_FILE = BASE / "neural_network" / "neural_network_predictions.csv"

OUTPUT_DIR = BASE / "factor_analysis" / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MONTHLY_OUTPUT = OUTPUT_DIR / "portfolio_characteristics_monthly.csv"

SUMMARY_OUTPUT = OUTPUT_DIR / "portfolio_characteristics_summary.csv"


# ============================================================
# 2. CHECK FILES
# ============================================================

for file in [MASTER_FILE, EN_FILE, NN_FILE]:

    if not file.exists():
        raise FileNotFoundError(f"Missing file: {file}")


# ============================================================
# 3. CONNECT TO DUCKDB
# ============================================================

con = duckdb.connect()

con.execute("SET threads TO 4")

master_path = MASTER_FILE.as_posix().replace("'", "''")
en_path = EN_FILE.as_posix().replace("'", "''")
nn_path = NN_FILE.as_posix().replace("'", "''")


# ============================================================
# 4. LOAD MASTER DATA
# ============================================================

print("Loading master panel...")

con.execute(f"""
CREATE VIEW master AS

SELECT

    CAST(formation_month AS DATE) AS formation_month,

    CAST(permno AS BIGINT) AS permno,

    CAST(me AS DOUBLE) AS me,

    CAST(be_me AS DOUBLE) AS be_me,

    CAST(ope_be AS DOUBLE) AS ope_be,

    CAST(at_gr1 AS DOUBLE) AS at_gr1

FROM read_parquet('{master_path}')
""")


# ============================================================
# 5. DEFINE CHARACTERISTICS
# ============================================================

CHARACTERISTICS = [
    "me",
    "be_me",
    "ope_be",
    "at_gr1"
]


# ============================================================
# 6. PROCESS EACH MODEL
# ============================================================

def process_model(model_name, prediction_file):

    print(f"\nProcessing {model_name}...")

    prediction_path = prediction_file.as_posix().replace("'", "''")

    con.execute("DROP VIEW IF EXISTS ranked")
    con.execute("DROP VIEW IF EXISTS matched")
    con.execute("DROP VIEW IF EXISTS predictions")

    # --------------------------------------------------------
    # Load predictions
    # --------------------------------------------------------

    con.execute(f"""
    CREATE VIEW predictions AS

    SELECT

        CAST(date AS DATE) AS formation_date,

        CAST(return_month AS DATE) AS return_month,

        CAST(permno AS BIGINT) AS permno,

        CAST(me AS DOUBLE) AS me,

        CAST(ret_exc_lead1m AS DOUBLE) AS ret_exc_lead1m,

        CAST(prediction AS DOUBLE) AS prediction

    FROM read_csv(
        '{prediction_path}',
        header = true,
        all_varchar = true
    )
    """)

    # --------------------------------------------------------
    # Validate predictions
    # --------------------------------------------------------

    duplicate_count = con.execute("""
    SELECT COUNT(*)
    FROM (
        SELECT formation_date, permno
        FROM predictions
        GROUP BY formation_date, permno
        HAVING COUNT(*) > 1
    )
    """).fetchone()[0]

    if duplicate_count > 0:
        raise ValueError(
            f"{model_name}: Duplicate stock-month predictions."
        )

    # --------------------------------------------------------
    # Match predictions with master characteristics
    # --------------------------------------------------------

    con.execute("""
    CREATE VIEW matched AS

    SELECT

        p.formation_date,

        p.return_month,

        p.permno,

        p.me AS portfolio_weight,

        p.prediction,

        m.me,

        m.be_me,

        m.ope_be,

        m.at_gr1

    FROM predictions p

    INNER JOIN master m

        ON DATE_TRUNC('month', p.formation_date)
           = m.formation_month

        AND p.permno = m.permno

    WHERE p.formation_date IS NOT NULL

      AND p.return_month IS NOT NULL

      AND p.permno IS NOT NULL

      AND p.me > 0

      AND p.ret_exc_lead1m IS NOT NULL

      AND p.prediction IS NOT NULL
    """)

    matched_count = con.execute("""
    SELECT COUNT(*) FROM matched
    """).fetchone()[0]

    prediction_count = con.execute("""
    SELECT COUNT(*)
    FROM predictions
    WHERE formation_date IS NOT NULL
      AND return_month IS NOT NULL
      AND permno IS NOT NULL
      AND me > 0
      AND ret_exc_lead1m IS NOT NULL
      AND prediction IS NOT NULL
    """).fetchone()[0]

    if matched_count != prediction_count:
        raise ValueError(
            f"{model_name}: Only {matched_count:,} of "
            f"{prediction_count:,} eligible predictions matched "
            "the master panel. Check dates and PERMNO identifiers."
        )

    print(f"Matched observations: {matched_count:,}")

    # --------------------------------------------------------
    # Sort stocks into ten deciles
    # Same method as factor construction
    # --------------------------------------------------------

    con.execute("""
    CREATE VIEW ranked AS

    WITH ranked_stocks AS (

        SELECT

            *,

            ROW_NUMBER() OVER (

                PARTITION BY formation_date

                ORDER BY prediction, permno

            ) AS stock_rank,

            COUNT(*) OVER (

                PARTITION BY formation_date

            ) AS number_of_stocks

        FROM matched

    )

    SELECT

        *,

        LEAST(
            10,
            CAST(
                FLOOR(
                    (stock_rank - 1) * 10.0 / number_of_stocks
                ) AS INTEGER
            ) + 1
        ) AS decile

    FROM ranked_stocks
    """)

    # --------------------------------------------------------
    # Value-weighted characteristics by month and decile
    # --------------------------------------------------------

    monthly = con.execute("""
    SELECT

        return_month,

        decile,

        COUNT(*) AS number_of_stocks,

        SUM(portfolio_weight) AS total_market_equity,

        SUM(portfolio_weight * me)
            / SUM(portfolio_weight)
            AS vw_me,

        SUM(portfolio_weight * be_me)
            FILTER (WHERE be_me IS NOT NULL)
            /
        NULLIF(
            SUM(portfolio_weight)
                FILTER (WHERE be_me IS NOT NULL),
            0
        ) AS vw_be_me,

        SUM(portfolio_weight * ope_be)
            FILTER (WHERE ope_be IS NOT NULL)
            /
        NULLIF(
            SUM(portfolio_weight)
                FILTER (WHERE ope_be IS NOT NULL),
            0
        ) AS vw_ope_be,

        SUM(portfolio_weight * at_gr1)
            FILTER (WHERE at_gr1 IS NOT NULL)
            /
        NULLIF(
            SUM(portfolio_weight)
                FILTER (WHERE at_gr1 IS NOT NULL),
            0
        ) AS vw_at_gr1

    FROM ranked

    WHERE decile IN (1, 10)

    GROUP BY return_month, decile

    ORDER BY return_month, decile
    """).df()

    monthly["model"] = model_name

    return monthly


# ============================================================
# 7. RUN BOTH MODELS
# ============================================================

en_monthly = process_model(
    "Elastic Net",
    EN_FILE
)

nn_monthly = process_model(
    "Neural Network",
    NN_FILE
)

monthly_results = pd.concat(
    [en_monthly, nn_monthly],
    ignore_index=True
)


# ============================================================
# 8. CHECK PORTFOLIO COVERAGE
# ============================================================

for model in ["Elastic Net", "Neural Network"]:

    subset = monthly_results[
        monthly_results["model"] == model
    ]

    months = subset["return_month"].nunique()

    deciles = (
        subset.groupby("return_month")["decile"]
        .nunique()
    )

    if not (deciles == 2).all():
        raise ValueError(
            f"{model}: Some months are missing D1 or D10."
        )

    if months != 431:
        raise ValueError(
            f"{model}: Expected 431 months, found {months}."
        )

    print(f"{model}: {months} months verified.")


# ============================================================
# 9. SAVE MONTHLY RESULTS
# ============================================================

monthly_results.to_csv(
    MONTHLY_OUTPUT,
    index=False
)


# ============================================================
# 10. CALCULATE AVERAGE PORTFOLIO CHARACTERISTICS
# ============================================================

print("\nCalculating average portfolio characteristics...")

characteristic_columns = {
    "me": "vw_me",
    "be_me": "vw_be_me",
    "ope_be": "vw_ope_be",
    "at_gr1": "vw_at_gr1"
}

summary_rows = []

for model in ["Elastic Net", "Neural Network"]:

    subset = monthly_results[
        monthly_results["model"] == model
    ]

    for characteristic, column in characteristic_columns.items():

        d1 = subset.loc[
            subset["decile"] == 1,
            column
        ].mean()

        d10 = subset.loc[
            subset["decile"] == 10,
            column
        ].mean()

        summary_rows.append({

            "Model": model,

            "Characteristic": characteristic,

            "D1_Short": d1,

            "D10_Long": d10,

            "D10_minus_D1": d10 - d1,

            "Months": subset["return_month"].nunique()

        })


# ============================================================
# 11. SAVE SUMMARY
# ============================================================

summary = pd.DataFrame(summary_rows)

summary.to_csv(
    SUMMARY_OUTPUT,
    index=False
)


# ============================================================
# 12. FINISH
# ============================================================

print("\n" + "=" * 60)

print("PORTFOLIO CHARACTERISTICS COMPLETED")

print("=" * 60)

print("\nSummary:")

print(
    summary.round(4).to_string(index=False)
)

print("\nOutput files:")

print(MONTHLY_OUTPUT)

print(SUMMARY_OUTPUT)

con.close()
