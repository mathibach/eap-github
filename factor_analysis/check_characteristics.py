
from pathlib import Path
import duckdb


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

MASTER_FILE = BASE / "processed" / "master_panel.parquet"

EN_FILE = BASE / "elastic_net" / "elastic_net_predictions.csv"

NN_FILE = BASE / "neural_network" / "neural_network_predictions.csv"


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

master = MASTER_FILE.as_posix().replace("'", "''")


# ============================================================
# 4. DEFINE MODELS
# ============================================================

models = [
    ("Elastic Net", EN_FILE),
    ("Neural Network", NN_FILE)
]


# ============================================================
# 5. CHECK MARKET EQUITY CONSISTENCY
# ============================================================

print("\n" + "=" * 70)
print("MARKET EQUITY CONSISTENCY")
print("=" * 70)


for model_name, prediction_file in models:

    print("\n" + "-" * 70)
    print(model_name)
    print("-" * 70)

    prediction_path = prediction_file.as_posix().replace("'", "''")

    result = con.execute(f"""

        WITH matched AS (

            SELECT

                TRY_CAST(p.me AS DOUBLE) AS prediction_me,

                CAST(m.me AS DOUBLE) AS master_me

            FROM read_csv(
                '{prediction_path}',
                header = true,
                all_varchar = true
            ) p

            INNER JOIN read_parquet('{master}') m

                ON TRY_CAST(p.permno AS BIGINT) = m.permno

                AND DATE_TRUNC(
                    'month',
                    TRY_CAST(p.date AS DATE)
                ) = m.formation_month

            WHERE TRY_CAST(p.me AS DOUBLE) IS NOT NULL

              AND m.me IS NOT NULL

        )

        SELECT

            COUNT(*) AS observations,

            AVG(
                ABS(prediction_me - master_me)
            ) AS mean_absolute_difference,

            MAX(
                ABS(prediction_me - master_me)
            ) AS maximum_difference,

            SUM(

                CASE

                    WHEN ABS(
                        prediction_me - master_me
                    ) / NULLIF(ABS(master_me), 0) > 0.000001

                    THEN 1

                    ELSE 0

                END

            ) AS mismatched_observations

        FROM matched

    """).df()

    print(result.to_string(index=False))


# ============================================================
# 6. INSPECT EXTREME CHARACTERISTICS
# ============================================================

for model_name, prediction_file in models:

    print("\n" + "=" * 70)
    print("EXTREME CHARACTERISTICS:", model_name)
    print("=" * 70)

    prediction_path = prediction_file.as_posix().replace("'", "''")

    for characteristic in ["ope_be", "at_gr1"]:

        print("\n" + "-" * 70)
        print("CHARACTERISTIC:", characteristic)
        print("-" * 70)

        result = con.execute(f"""

            WITH matched AS (

                SELECT

                    CAST(p.date AS DATE) AS formation_date,

                    CAST(p.return_month AS DATE) AS return_month,

                    TRY_CAST(p.permno AS BIGINT) AS permno,

                    TRY_CAST(p.me AS DOUBLE) AS me,

                    TRY_CAST(p.prediction AS DOUBLE) AS prediction,

                    CAST(m.be_me AS DOUBLE) AS be_me,

                    CAST(m.ope_be AS DOUBLE) AS ope_be,

                    CAST(m.at_gr1 AS DOUBLE) AS at_gr1

                FROM read_csv(
                    '{prediction_path}',
                    header = true,
                    all_varchar = true
                ) p

                INNER JOIN read_parquet('{master}') m

                    ON TRY_CAST(p.permno AS BIGINT) = m.permno

                    AND DATE_TRUNC(
                        'month',
                        TRY_CAST(p.date AS DATE)
                    ) = m.formation_month

            ),

            ranked AS (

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

            ),

            deciles AS (

                SELECT

                    *,

                    LEAST(

                        10,

                        CAST(

                            FLOOR(

                                (stock_rank - 1) * 10.0
                                / number_of_stocks

                            ) AS INTEGER

                        ) + 1

                    ) AS decile

                FROM ranked

            )

            SELECT

                formation_date,

                return_month,

                permno,

                decile,

                me,

                be_me,

                ope_be,

                at_gr1

            FROM deciles

            WHERE decile IN (1, 10)

              AND {characteristic} IS NOT NULL

            ORDER BY ABS({characteristic}) DESC

            LIMIT 20

        """).df()

        print(result.to_string(index=False))


# ============================================================
# 7. FINISH
# ============================================================

con.close()

print("\n" + "=" * 70)
print("CHARACTERISTICS DIAGNOSTIC COMPLETED")
print("=" * 70)
