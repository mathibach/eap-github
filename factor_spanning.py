
import numpy as np
import pandas as pd
import statsmodels.api as sm

from pathlib import Path
from scipy.stats import f


# ============================================================
# 1. SETTINGS
# ============================================================

BASE = Path(__file__).resolve().parent

EN_FILE = BASE / "elastic_net" / "elastic_net_factor.csv"

NN_FILE = BASE / "neural_network" / "neural_network_factor.csv"

FF5_FILE = BASE / "audit_results" / "ff5_cleaned.csv"

OUTPUT_DIR = BASE / "results"

OUTPUT_DIR.mkdir(exist_ok=True)

REGRESSION_OUTPUT = OUTPUT_DIR / "factor_spanning_regressions.csv"

SUMMARY_OUTPUT = OUTPUT_DIR / "factor_spanning_summary.csv"

GRS_OUTPUT = OUTPUT_DIR / "factor_spanning_grs.csv"

HAC_LAGS = 6

FF5_FACTORS = [
    "Mkt-RF",
    "SMB",
    "HML",
    "RMW",
    "CMA"
]


# ============================================================
# 2. LOAD DATA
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

ff5 = pd.read_csv(
    FF5_FILE,
    parse_dates=["date"]
)

ff5 = ff5.rename(
    columns={"date": "return_month"}
)


# ============================================================
# 3. CHECK DATA
# ============================================================

print("Checking input data...")

if en["return_month"].duplicated().any():
    raise ValueError("Duplicate dates in Elastic Net factor.")

if nn["return_month"].duplicated().any():
    raise ValueError("Duplicate dates in Neural Network factor.")

if ff5["return_month"].duplicated().any():
    raise ValueError("Duplicate dates in FF5 data.")

required_en = ["return_month", "EN"]
required_nn = ["return_month", "NN"]
required_ff5 = ["return_month"] + FF5_FACTORS

for data, required, name in [
    (en, required_en, "Elastic Net"),
    (nn, required_nn, "Neural Network"),
    (ff5, required_ff5, "FF5")
]:

    missing = set(required) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing columns in {name}: {missing}"
        )

    if data[required].isna().any().any():
        raise ValueError(
            f"Missing values in {name}."
        )


# ============================================================
# 4. MERGE FACTORS
# ============================================================

print("\nMerging factors...")

data = en.merge(
    nn,
    on="return_month",
    how="inner",
    validate="one_to_one"
)

data = data.merge(
    ff5[required_ff5],
    on="return_month",
    how="inner",
    validate="one_to_one"
)

data = data.sort_values(
    "return_month"
).reset_index(drop=True)

if len(data) != 431:
    raise ValueError(
        f"Expected 431 observations, found {len(data)}."
    )

if data.isna().any().any():
    raise ValueError(
        "Missing observations after merging."
    )

print(f"Matched observations: {len(data)}")

print(
    "Sample period:",
    data["return_month"].min(),
    "to",
    data["return_month"].max()
)

print("All factor returns are in decimal form.")


# ============================================================
# 5. DEFINE REGRESSION SPECIFICATIONS
# ============================================================

specifications = {

    "EN_on_FF5": {
        "dependent": "EN",
        "independent": FF5_FACTORS
    },

    "NN_on_FF5": {
        "dependent": "NN",
        "independent": FF5_FACTORS
    },

    "NN_on_FF5_EN": {
        "dependent": "NN",
        "independent": FF5_FACTORS + ["EN"]
    },

    "EN_on_FF5_NN": {
        "dependent": "EN",
        "independent": FF5_FACTORS + ["NN"]
    }

}


# ============================================================
# 6. RUN REGRESSIONS
# ============================================================

print("\nRunning factor spanning regressions...")

regression_results = []

summary_results = []

for name, specification in specifications.items():

    dependent = specification["dependent"]

    independent = specification["independent"]

    X = sm.add_constant(
        data[independent]
    )

    y = data[dependent]

    model = sm.OLS(
        y,
        X
    ).fit(
        cov_type="HAC",
        cov_kwds={
            "maxlags": HAC_LAGS
        }
    )

    print("\n" + "=" * 60)

    print(name)

    print("=" * 60)

    print(model.summary())

    # Store coefficients and Newey-West statistics.

    for variable in model.params.index:

        regression_results.append({

            "Model": name,

            "Variable": variable,

            "Coefficient": model.params[variable],

            "Std_Error": model.bse[variable],

            "t_statistic": model.tvalues[variable],

            "p_value": model.pvalues[variable]

        })

    # Store model-level statistics.

    alpha = model.params["const"]

    summary_results.append({

        "Model": name,

        "Dependent_variable": dependent,

        "Alpha_monthly": alpha,

        "Alpha_annualized": alpha * 12,

        "Alpha_std_error": model.bse["const"],

        "Alpha_t_statistic": model.tvalues["const"],

        "Alpha_p_value": model.pvalues["const"],

        "Adjusted_R2": model.rsquared_adj,

        "Observations": int(model.nobs)

    })


# ============================================================
# 7. SAVE REGRESSION RESULTS
# ============================================================

regression_results = pd.DataFrame(
    regression_results
)

regression_results.to_csv(
    REGRESSION_OUTPUT,
    index=False
)

summary_results = pd.DataFrame(
    summary_results
)

summary_results.to_csv(
    SUMMARY_OUTPUT,
    index=False
)

print("\nSaved regression results.")


# ============================================================
# 8. JOINT GRS TEST
# ============================================================

print("\nRunning joint GRS spanning test...")

# Test whether FF5 jointly spans EN and NN.

Y = data[
    ["EN", "NN"]
].to_numpy()

X = data[
    FF5_FACTORS
].to_numpy()

T, N = Y.shape

K = X.shape[1]

X_with_constant = np.column_stack([
    np.ones(T),
    X
])

# Estimate both test-asset regressions.

coefficients = np.linalg.lstsq(
    X_with_constant,
    Y,
    rcond=None
)[0]

alphas = coefficients[0, :]

residuals = (
    Y - X_with_constant @ coefficients
)

# Residual covariance matrix.

sigma_e = (
    residuals.T @ residuals
) / (T - K - 1)

# Covariance matrix of benchmark factors.

sigma_f = np.cov(
    X,
    rowvar=False,
    ddof=1
)

# Mean benchmark factor returns.

mean_f = X.mean(axis=0)

# Calculate GRS statistic.

alpha_term = (
    alphas.T
    @ np.linalg.solve(sigma_e, alphas)
)

sharpe_term = (
    mean_f.T
    @ np.linalg.solve(sigma_f, mean_f)
)

grs_statistic = (
    (T - N - K) / N
    * alpha_term
    / (1 + sharpe_term)
)

grs_p_value = f.sf(
    grs_statistic,
    N,
    T - N - K
)

grs_results = pd.DataFrame([{

    "Test": "Joint GRS test",

    "GRS_statistic": grs_statistic,

    "p_value": grs_p_value,

    "EN_alpha": alphas[0],

    "NN_alpha": alphas[1],

    "Observations": T,

    "Test_assets": N,

    "Benchmark_factors": K

}])

grs_results.to_csv(
    GRS_OUTPUT,
    index=False
)


# ============================================================
# 9. PRINT FINAL RESULTS
# ============================================================

print("\n" + "=" * 60)

print("FACTOR SPANNING COMPLETED")

print("=" * 60)

print("\nIndividual alpha results:")

print(
    summary_results[
        [
            "Model",
            "Alpha_monthly",
            "Alpha_t_statistic",
            "Alpha_p_value",
            "Adjusted_R2"
        ]
    ].to_string(index=False)
)

print("\nJoint GRS test:")

print("GRS statistic:", grs_statistic)

print("GRS p-value:", grs_p_value)

print("\nOutput files:")

print(REGRESSION_OUTPUT)

print(SUMMARY_OUTPUT)

print(GRS_OUTPUT)
