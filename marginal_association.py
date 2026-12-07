
#!/usr/bin/env python3

from pathlib import Path
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parent

MASTER_FILE = BASE / "processed" / "master_panel.parquet"

NN_FILE = (
    BASE / "neural_network" /
    "neural_network_predictions.csv"
)

EN_FILE = (
    BASE / "elastic_net" /
    "elastic_net_predictions.csv"
)

OUTPUT_DIR = BASE / "marginal_association"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DATE_COLUMN = "formation_date"
ID_COLUMN = "permno"

TARGET = "ret_exc_lead1m"

PREDICTORS = [
    "me",
    "be_me",
    "ope_be",
    "at_gr1"
]

NW_LAGS = 6


# ============================================================
# 2. LOAD MASTER DATA
# ============================================================

print("Loading master dataset...")

df = pd.read_parquet(MASTER_FILE)

df[DATE_COLUMN] = pd.to_datetime(
    df[DATE_COLUMN]
)

df[ID_COLUMN] = pd.to_numeric(
    df[ID_COLUMN],
    errors="coerce"
)

df = df.dropna(
    subset=[ID_COLUMN]
).copy()

df[ID_COLUMN] = df[ID_COLUMN].astype("int64")

print(f"Loaded {len(df):,} observations.")


# ============================================================
# 3. LOAD PREDICTIONS
# ============================================================

def load_predictions(file, model_name):

    print(f"\nLoading {model_name} predictions...")

    predictions = pd.read_csv(file)

    predictions["date"] = pd.to_datetime(
        predictions["date"]
    )

    predictions[ID_COLUMN] = pd.to_numeric(
        predictions[ID_COLUMN],
        errors="coerce"
    )

    predictions = predictions.dropna(
        subset=[ID_COLUMN]
    ).copy()

    predictions[ID_COLUMN] = predictions[
        ID_COLUMN
    ].astype("int64")

    predictions = predictions.rename(
        columns={
            "date": DATE_COLUMN
        }
    )

    print(
        f"Loaded {len(predictions):,} predictions."
    )

    return predictions


nn = load_predictions(
    NN_FILE,
    "Neural Network"
)

en = load_predictions(
    EN_FILE,
    "Elastic Net"
)


# ============================================================
# 4. MERGE PREDICTIONS WITH MASTER DATA
# ============================================================


def merge_data(predictions, model_name):

    print(f"\nMerging {model_name} data...")

    master = df.copy()
    predictions = predictions.copy()

    master[DATE_COLUMN] = pd.to_datetime(
        master[DATE_COLUMN]
    )

    predictions[DATE_COLUMN] = pd.to_datetime(
        predictions[DATE_COLUMN]
    )

    # Standardize PERMNO.

    master[ID_COLUMN] = pd.to_numeric(
        master[ID_COLUMN],
        errors="coerce"
    )

    predictions[ID_COLUMN] = pd.to_numeric(
        predictions[ID_COLUMN],
        errors="coerce"
    )

    master = master.dropna(
        subset=[ID_COLUMN]
    )

    predictions = predictions.dropna(
        subset=[ID_COLUMN]
    )

    master[ID_COLUMN] = master[ID_COLUMN].astype("int64")

    predictions[ID_COLUMN] = predictions[
        ID_COLUMN
    ].astype("int64")

    # Remove variables already contained in master.

    predictions = predictions.drop(
        columns=[
            TARGET,
            "me"
        ],
        errors="ignore"
    )

    # Merge.

    merged = predictions.merge(
        master[
            [
                DATE_COLUMN,
                ID_COLUMN,
                *PREDICTORS,
                TARGET
            ]
        ],
        on=[DATE_COLUMN, ID_COLUMN],
        how="inner",
        validate="one_to_one"
    )

    print(
        f"Merged observations: {len(merged):,}"
    )

    return merged



nn_data = merge_data(
    nn,
    "Neural Network"
)

en_data = merge_data(
    en,
    "Elastic Net"
)


# ============================================================
# 5. CLEAN DATA
# ============================================================

def clean_data(data):

    data = data.copy()

    columns = [
        "prediction",
        TARGET,
        *PREDICTORS
    ]

    for col in columns:

        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

        data[col] = data[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    data = data.dropna(
        subset=columns
    ).copy()

    return data


nn_data = clean_data(nn_data)

en_data = clean_data(en_data)


# ============================================================
# 6. CALCULATE MONTHLY MARGINAL ASSOCIATIONS
# ============================================================

def calculate_marginal_associations(
    data,
    model_name
):

    print(
        f"\nCalculating marginal associations: {model_name}"
    )

    results = []

    for date, group in data.groupby(
        DATE_COLUMN,
        sort=True
    ):

        if len(group) < 30:
            continue

        y = group["prediction"].to_numpy(
            dtype=float
        )

        X = group[PREDICTORS].astype(
            float
        )

        X = sm.add_constant(
            X,
            has_constant="add"
        )

        try:

            model = sm.OLS(
                y,
                X
            ).fit()

            row = {
                "date": date,
                "observations": len(group)
            }

            for predictor in PREDICTORS:

                row[predictor] = model.params[
                    predictor
                ]

            results.append(row)

        except Exception as error:

            print(
                f"Skipped {date}: {error}"
            )

    results = pd.DataFrame(results)

    if results.empty:

        raise ValueError(
            f"No valid monthly regressions for {model_name}"
        )

    results["model"] = model_name

    return results


nn_results = calculate_marginal_associations(
    nn_data,
    "Neural Network"
)

en_results = calculate_marginal_associations(
    en_data,
    "Elastic Net"
)


# ============================================================
# 7. NEWey-WEST SUMMARY STATISTICS
# ============================================================

def summarize_associations(
    results,
    model_name
):

    print(
        f"\nSummarizing: {model_name}"
    )

    summary = []

    for predictor in PREDICTORS:

        series = results[predictor].dropna()

        if len(series) <= NW_LAGS + 1:
            continue

        regression = sm.OLS(
            series.to_numpy(),
            np.ones((len(series), 1))
        ).fit(
            cov_type="HAC",
            cov_kwds={
                "maxlags": NW_LAGS
            }
        )

        summary.append({

            "model": model_name,

            "predictor": predictor,

            "mean_marginal_association": float(
                series.mean()
            ),

            "standard_error": float(
                regression.bse[0]
            ),

            "t_statistic": float(
                regression.tvalues[0]
            ),

            "p_value": float(
                regression.pvalues[0]
            ),

            "months": int(
                len(series)
            )

        })

    return pd.DataFrame(summary)


nn_summary = summarize_associations(
    nn_results,
    "Neural Network"
)

en_summary = summarize_associations(
    en_results,
    "Elastic Net"
)

summary = pd.concat(
    [
        nn_summary,
        en_summary
    ],
    ignore_index=True
)


# ============================================================
# 8. SAVE RESULTS
# ============================================================

print("\nSaving results...")

monthly_results = pd.concat(
    [
        nn_results,
        en_results
    ],
    ignore_index=True
)

monthly_results.to_csv(
    OUTPUT_DIR / "monthly_marginal_associations.csv",
    index=False
)

summary.to_csv(
    OUTPUT_DIR / "marginal_association_summary.csv",
    index=False
)

summary.to_json(
    OUTPUT_DIR / "marginal_association_summary.json",
    orient="records",
    indent=4
)


# ============================================================
# 9. DISPLAY RESULTS
# ============================================================

print("\n" + "=" * 70)

print("MARGINAL ASSOCIATION RESULTS")

print("=" * 70)

print(
    summary.to_string(
        index=False
    )
)

print("\nFiles saved:")

print(
    OUTPUT_DIR / "monthly_marginal_associations.csv"
)

print(
    OUTPUT_DIR / "marginal_association_summary.csv"
)

print(
    OUTPUT_DIR / "marginal_association_summary.json"
)

print("\nMARGINAL ASSOCIATION COMPLETED SUCCESSFULLY.")
