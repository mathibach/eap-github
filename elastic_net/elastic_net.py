
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.linear_model import ElasticNet
from sklearn.metrics import mean_squared_error
from sklearn.exceptions import ConvergenceWarning


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parents[1]

INPUT_FILE = BASE / "processed" / "master_panel.parquet"

OUTPUT_DIR = BASE / "elastic_net"

OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "elastic_net_predictions.csv"

SUMMARY_FILE = OUTPUT_DIR / "elastic_net_summary.json"

MODEL_FILE = OUTPUT_DIR / "elastic_net_model.joblib"


# ============================================================
# 2. MODEL SPECIFICATION
# ============================================================

DATE_COLUMN = "formation_date"

TARGET = "ret_exc_lead1m"

ID_COLUMN = "permno"

PREDICTORS = [
    "me",
    "be_me",
    "ope_be",
    "at_gr1"
]

CUTOFF_DATE = pd.Timestamp("1989-12-31")

VALIDATION_FRACTION = 0.20

MAX_MISSING_FRACTION = 0.30

L1_RATIO = 0.50

MAX_ITER = 10000

TOLERANCE = 0.0001


# ============================================================
# 3. LOAD MASTER DATASET
# ============================================================

print("Loading master dataset...")

if not INPUT_FILE.exists():
    raise FileNotFoundError(
        f"Master dataset not found: {INPUT_FILE}"
    )

columns = [
    DATE_COLUMN,
    "return_month",
    ID_COLUMN,
    *PREDICTORS,
    TARGET
]

df = pd.read_parquet(
    INPUT_FILE,
    columns=columns
)

df[DATE_COLUMN] = pd.to_datetime(
    df[DATE_COLUMN]
)

df["return_month"] = pd.to_datetime(
    df["return_month"]
)

print(f"Loaded {len(df):,} observations.")


# ============================================================
# 4. CLEAN MODEL VARIABLES
# ============================================================

print("Preparing model variables...")

for col in PREDICTORS + [TARGET]:

    df[col] = df[col].replace(
        [np.inf, -np.inf],
        np.nan
    )

# Keep only observations with a valid future return.

df = df.dropna(
    subset=[TARGET]
).copy()

# Preserve original market equity for value weighting.

df["me_original"] = df["me"].copy()

print("Original market equity preserved.")


# ============================================================
# 5. CHECK PREDICTOR MISSINGNESS
# ============================================================

print("Checking predictor missingness...")

missing_fractions = df[PREDICTORS].isna().mean()

for predictor in PREDICTORS:

    print(
        f"{predictor}: {missing_fractions[predictor]:.2%} missing"
    )

    if missing_fractions[predictor] >= MAX_MISSING_FRACTION:

        raise ValueError(
            f"{predictor} exceeds the missingness threshold."
        )

    if (
        df.groupby(DATE_COLUMN)[predictor]
        .count()
        .eq(0)
        .any()
    ):

        raise ValueError(
            f"{predictor} has an entirely missing month."
        )


# ============================================================
# 6. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nCreating train, validation and test samples...")

all_dates = sorted(
    df[DATE_COLUMN].unique()
)

train_dates = [
    date for date in all_dates
    if date <= CUTOFF_DATE
]

test_dates = [
    date for date in all_dates
    if date > CUTOFF_DATE
]

if len(train_dates) < 2 or not test_dates:

    raise ValueError(
        "Insufficient dates for train/validation/test split."
    )

n_validation_dates = max(
    1,
    int(np.ceil(
        len(train_dates) * VALIDATION_FRACTION
    ))
)

n_validation_dates = min(
    n_validation_dates,
    len(train_dates) - 1
)

validation_dates = set(
    train_dates[-n_validation_dates:]
)

fit_dates = set(train_dates) - validation_dates

print("\nSample periods:")

print(
    "Training:",
    min(fit_dates),
    "to",
    max(fit_dates)
)

print(
    "Validation:",
    min(validation_dates),
    "to",
    max(validation_dates)
)

print(
    "Test:",
    min(test_dates),
    "to",
    max(test_dates)
)


# ============================================================
# 7. CROSS-SECTIONAL RANKING
# ============================================================

print("\nRanking characteristics by date...")

ranked = (
    df.groupby(DATE_COLUMN)[PREDICTORS]
    .rank(method="average", pct=True)
    .sub(0.5)
    .fillna(0.0)
)

# Replace model inputs with ranked characteristics.
# Original market equity remains preserved in me_original.

df[PREDICTORS] = ranked


# ============================================================
# 8. CREATE MODEL SAMPLES
# ============================================================

train_mask = df[DATE_COLUMN].isin(fit_dates)

validation_mask = df[DATE_COLUMN].isin(validation_dates)

test_mask = df[DATE_COLUMN] > CUTOFF_DATE

X_train = df.loc[
    train_mask, PREDICTORS
].to_numpy(dtype=np.float64)

y_train = df.loc[
    train_mask, TARGET
].to_numpy(dtype=np.float64)

X_validation = df.loc[
    validation_mask, PREDICTORS
].to_numpy(dtype=np.float64)

y_validation = df.loc[
    validation_mask, TARGET
].to_numpy(dtype=np.float64)

X_test = df.loc[
    test_mask, PREDICTORS
].to_numpy(dtype=np.float64)

print("\nSample sizes:")

print(f"Training:   {len(y_train):,}")
print(f"Validation: {len(y_validation):,}")
print(f"Test:       {len(X_test):,}")


# ============================================================
# 9. SELECT REGULARIZATION PARAMETER
# ============================================================

print("\nSelecting optimal regularization parameter...")

y_centered = y_train - y_train.mean()

alpha_max = (
    np.max(
        np.abs(X_train.T @ y_centered)
    )
    /
    (len(y_train) * L1_RATIO)
)

if not np.isfinite(alpha_max) or alpha_max <= 0:

    raise ValueError(
        "Could not calculate a valid alpha grid."
    )

alpha_grid = np.geomspace(
    alpha_max,
    alpha_max * 1e-4,
    30
)

best_alpha = None

best_mse = np.inf

candidate_model = ElasticNet(
    alpha=float(alpha_grid[0]),
    l1_ratio=L1_RATIO,
    fit_intercept=True,
    max_iter=MAX_ITER,
    tol=TOLERANCE,
    warm_start=True
)

for alpha in alpha_grid:

    candidate_model.set_params(
        alpha=float(alpha)
    )

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter(
            "always",
            ConvergenceWarning
        )

        candidate_model.fit(
            X_train,
            y_train
        )

    if any(
        issubclass(
            warning.category,
            ConvergenceWarning
        )
        for warning in caught
    ):

        print(
            f"Warning: convergence issue at alpha={alpha:.8g}"
        )

    validation_predictions = candidate_model.predict(
        X_validation
    )

    mse = mean_squared_error(
        y_validation,
        validation_predictions
    )

    print(
        f"Alpha: {alpha:.8g} | "
        f"Validation MSE: {mse:.8g}"
    )

    if mse < best_mse:

        best_mse = mse

        best_alpha = float(alpha)


print("\nBest alpha:", best_alpha)

print("Best validation MSE:", best_mse)


# ============================================================
# 10. FIT FINAL ELASTIC NET
# ============================================================

print("\nFitting final Elastic Net model...")

model = ElasticNet(
    alpha=best_alpha,
    l1_ratio=L1_RATIO,
    fit_intercept=True,
    max_iter=MAX_ITER,
    tol=TOLERANCE
)

model.fit(
    X_train,
    y_train
)

print("\nEstimated coefficients:")

for predictor, coefficient in zip(
    PREDICTORS,
    model.coef_
):

    print(
        f"{predictor}: {coefficient:.8f}"
    )

print(
    "Intercept:",
    model.intercept_
)


# ============================================================
# 11. GENERATE OUT-OF-SAMPLE PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

predictions = model.predict(X_test)

# Preserve original, non-ranked market equity.

test_results = df.loc[
    test_mask,
    [
        DATE_COLUMN,
        "return_month",
        ID_COLUMN,
        "me_original",
        TARGET
    ]
].copy()

test_results["prediction"] = predictions

test_results = test_results.rename(
    columns={
        DATE_COLUMN: "date",
        "me_original": "me"
    }
)

# Save predictions and original market equity.

test_results.to_csv(
    OUTPUT_FILE,
    index=False
)

print(
    f"Saved {len(test_results):,} predictions."
)


# ============================================================
# 12. SAVE MODEL
# ============================================================

joblib.dump(
    {
        "model": model,
        "predictors": PREDICTORS,
        "l1_ratio": L1_RATIO,
        "best_alpha": best_alpha,
        "cutoff_date": CUTOFF_DATE
    },
    MODEL_FILE
)


# ============================================================
# 13. SAVE SUMMARY
# ============================================================

summary = {

    "model": "Elastic Net",

    "input_file": str(INPUT_FILE),

    "predictors": PREDICTORS,

    "target": TARGET,

    "l1_ratio": L1_RATIO,

    "best_alpha": best_alpha,

    "validation_mse": float(best_mse),

    "training_observations": len(y_train),

    "validation_observations": len(y_validation),

    "test_observations": len(X_test),

    "training_start": str(min(fit_dates)),

    "training_end": str(max(fit_dates)),

    "validation_start": str(min(validation_dates)),

    "validation_end": str(max(validation_dates)),

    "test_start": str(min(test_dates)),

    "test_end": str(max(test_dates)),

    "missing_fractions": {
        key: float(value)
        for key, value in missing_fractions.items()
    },

    "coefficients": {
        predictor: float(coefficient)
        for predictor, coefficient in zip(
            PREDICTORS,
            model.coef_
        )
    },

    "intercept": float(model.intercept_)

}

with open(
    SUMMARY_FILE,
    "w"
) as file:

    json.dump(
        summary,
        file,
        indent=4
    )


# ============================================================
# 14. FINISH
# ============================================================

print("\n" + "=" * 60)

print("ELASTIC NET COMPLETED SUCCESSFULLY")

print("=" * 60)

print("\nFiles created:")

print(OUTPUT_FILE)

print(SUMMARY_FILE)

print(MODEL_FILE)
