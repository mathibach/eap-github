
#!/usr/bin/env python3

from pathlib import Path
import json
import math
import random

import numpy as np
import pandas as pd
import torch

from torch import nn


# ============================================================
# 1. SETTINGS
# ============================================================

# Works whether this file is in the project root or
# inside the neural_network folder.

SCRIPT_DIR = Path(__file__).resolve().parent

if SCRIPT_DIR.name == "neural_network":
    BASE = SCRIPT_DIR.parent
    OUTPUT_DIR = SCRIPT_DIR
else:
    BASE = SCRIPT_DIR
    OUTPUT_DIR = BASE / "neural_network"

INPUT_FILE = BASE / "processed" / "master_panel.parquet"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_FILE = OUTPUT_DIR / "neural_network_predictions.csv"

SUMMARY_FILE = OUTPUT_DIR / "neural_network_summary.json"

MODEL_FILE = OUTPUT_DIR / "neural_network_model.pt"

BATCH_SIZE = 65536

VALIDATION_FRACTION = 0.20

MAX_MISSING_FRACTION = 0.30

LEARNING_RATE = 0.001

RANDOM_SEED = 12345

DEVICE = "auto"


# ============================================================
# 2. MODEL SPECIFICATION
# ============================================================

DATE_COLUMN = "formation_date"

TARGET = "ret_exc_lead1m"

ID_COLUMN = "permno"

RETURN_MONTH_COLUMN = "return_month"

PREDICTORS = [
    "me",
    "be_me",
    "ope_be",
    "at_gr1"
]

CUTOFF_DATE = pd.Timestamp("1989-12-31")

HIDDEN_SIZES = (30, 30, 30, 30, 30)


# ============================================================
# 3. SET RANDOM SEED
# ============================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 4. CHOOSE DEVICE
# ============================================================

def choose_device():

    if DEVICE != "auto":
        return torch.device(DEVICE)

    if torch.cuda.is_available():
        return torch.device("cuda")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


# ============================================================
# 5. NEURAL NETWORK ARCHITECTURE
# ============================================================

class FiveLayerNN(nn.Module):

    def __init__(self, n_features):

        super().__init__()

        layers = []

        input_size = n_features

        for layer_number, output_size in enumerate(
            HIDDEN_SIZES,
            start=1
        ):

            layers.extend([
                nn.Linear(input_size, output_size),
                nn.ReLU(),
                nn.LayerNorm(output_size)
            ])

            if layer_number in (2, 3, 4):

                layers.append(
                    nn.Dropout(p=0.10)
                )

            input_size = output_size

        layers.append(
            nn.Linear(input_size, 1)
        )

        self.network = nn.Sequential(*layers)

        self.apply(self.initialize_weights)

    @staticmethod
    def initialize_weights(module):

        if isinstance(module, nn.Linear):

            nn.init.kaiming_normal_(
                module.weight,
                mode="fan_in",
                nonlinearity="relu"
            )

            if module.bias is not None:
                nn.init.zeros_(module.bias)

        elif isinstance(module, nn.LayerNorm):

            nn.init.ones_(module.weight)

            nn.init.zeros_(module.bias)

    def forward(self, x):

        return self.network(x).squeeze(-1)


# ============================================================
# 6. LOAD MASTER DATASET
# ============================================================

def load_data():

    print("Loading master dataset...")

    if not INPUT_FILE.exists():

        raise FileNotFoundError(
            f"Master dataset not found: {INPUT_FILE}"
        )

    columns = [
        DATE_COLUMN,
        RETURN_MONTH_COLUMN,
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

    df[RETURN_MONTH_COLUMN] = pd.to_datetime(
        df[RETURN_MONTH_COLUMN]
    )

    print(f"Loaded {len(df):,} observations.")

    return df


# ============================================================
# 7. PREPARE MODEL DATA
# ============================================================

def prepare_data(df):

    print("Preparing model data...")

    # Handle infinite values.

    for col in PREDICTORS + [TARGET]:

        df[col] = df[col].replace(
            [np.inf, -np.inf],
            np.nan
        )

    # Keep observations with valid future returns.

    df = df.dropna(
        subset=[TARGET]
    ).copy()

    # Preserve original market equity for value weighting.

    df["me_original"] = df["me"].copy()

    # Check that all four agreed predictors are usable.

    missing_fractions = df[PREDICTORS].isna().mean()

    print("\nPredictor missingness:")

    for predictor in PREDICTORS:

        fraction = float(
            missing_fractions[predictor]
        )

        print(
            f"{predictor}: {fraction:.2%}"
        )

        if fraction >= MAX_MISSING_FRACTION:

            raise ValueError(
                f"{predictor} exceeds the missingness threshold."
            )

        empty_months = (
            df.groupby(DATE_COLUMN)[predictor]
            .count()
            .eq(0)
            .any()
        )

        if empty_months:

            raise ValueError(
                f"{predictor} has an empty monthly cross-section."
            )

    return df, missing_fractions


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

def create_splits(df):

    print("\nCreating sample periods...")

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
        math.ceil(
            len(train_dates) * VALIDATION_FRACTION
        )
    )

    n_validation_dates = min(
        n_validation_dates,
        len(train_dates) - 1
    )

    validation_dates = set(
        train_dates[-n_validation_dates:]
    )

    fit_dates = (
        set(train_dates) - validation_dates
    )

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

    return fit_dates, validation_dates


# ============================================================
# 9. CROSS-SECTIONAL RANKING
# ============================================================

def rank_predictors(df):

    print("\nRanking characteristics by date...")

    ranked = (
        df.groupby(DATE_COLUMN)[PREDICTORS]
        .rank(method="average", pct=True)
        .sub(0.5)
        .fillna(0.0)
    )

    df[PREDICTORS] = ranked

    return df


# ============================================================
# 10. CREATE MODEL ARRAYS
# ============================================================

def create_arrays(df, fit_dates, validation_dates):

    print("\nCreating model arrays...")

    train_mask = df[DATE_COLUMN].isin(
        fit_dates
    )

    validation_mask = df[DATE_COLUMN].isin(
        validation_dates
    )

    test_mask = df[DATE_COLUMN] > CUTOFF_DATE

    X_train = df.loc[
        train_mask, PREDICTORS
    ].to_numpy(dtype=np.float32)

    y_train = df.loc[
        train_mask, TARGET
    ].to_numpy(dtype=np.float32)

    X_validation = df.loc[
        validation_mask, PREDICTORS
    ].to_numpy(dtype=np.float32)

    y_validation = df.loc[
        validation_mask, TARGET
    ].to_numpy(dtype=np.float32)

    X_test = df.loc[
        test_mask, PREDICTORS
    ].to_numpy(dtype=np.float32)

    test_metadata = df.loc[
        test_mask,
        [
            DATE_COLUMN,
            RETURN_MONTH_COLUMN,
            ID_COLUMN,
            "me_original",
            TARGET
        ]
    ].copy()

    print("\nSample sizes:")

    print(f"Training:   {len(y_train):,}")

    print(f"Validation: {len(y_validation):,}")

    print(f"Test:       {len(X_test):,}")

    return (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        test_metadata
    )


# ============================================================
# 11. EVALUATE MODEL
# ============================================================

@torch.no_grad()
def evaluate(model, X, y, device):

    model.eval()

    total_squared_error = 0.0

    observations = 0

    for start in range(0, len(y), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            len(y)
        )

        xb = torch.from_numpy(
            X[start:end]
        ).to(device)

        yb = torch.from_numpy(
            y[start:end]
        ).to(device)

        predictions = model(xb)

        squared_error = torch.nn.functional.mse_loss(
            predictions,
            yb,
            reduction="sum"
        )

        total_squared_error += squared_error.item()

        observations += end - start

    return total_squared_error / observations


# ============================================================
# 12. TRAIN NEURAL NETWORK
# ============================================================

def train_model(
    X_train,
    y_train,
    X_validation,
    y_validation,
    device
):

    print("\nTraining Neural Network...")

    model = FiveLayerNN(
        len(PREDICTORS)
    ).to(device)

    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    epochs = 10 + math.floor(
        0.1 * parameter_count ** 0.75
    )

    patience = max(
        1,
        epochs // 5
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=patience
    )

    criterion = nn.MSELoss()

    rng = np.random.default_rng(
        RANDOM_SEED
    )

    batches = [
        (start, min(start + BATCH_SIZE, len(y_train)))
        for start in range(0, len(y_train), BATCH_SIZE)
    ]

    best_validation_loss = math.inf

    best_state = None

    print(
        f"Device: {device} | "
        f"Parameters: {parameter_count:,} | "
        f"Epochs: {epochs} | "
        f"Batch size: {BATCH_SIZE:,}"
    )

    for epoch in range(1, epochs + 1):

        model.train()

        squared_error = 0.0

        observations = 0

        for batch_index in rng.permutation(
            len(batches)
        ):

            start, end = batches[int(batch_index)]

            xb = torch.from_numpy(
                X_train[start:end]
            ).to(device)

            yb = torch.from_numpy(
                y_train[start:end]
            ).to(device)

            optimizer.zero_grad(
                set_to_none=True
            )

            predictions = model(xb)

            loss = criterion(
                predictions,
                yb
            )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()

            squared_error += loss.item() * (end - start)

            observations += end - start

        train_loss = squared_error / observations

        validation_loss = evaluate(
            model,
            X_validation,
            y_validation,
            device
        )

        scheduler.step(validation_loss)

        if validation_loss < best_validation_loss:

            best_validation_loss = validation_loss

            best_state = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.state_dict().items()
            }

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch:03d}/{epochs}: "
            f"Train MSE={train_loss:.8g} | "
            f"Validation MSE={validation_loss:.8g} | "
            f"LR={current_lr:.6g}",
            flush=True
        )

    if best_state is None:

        raise RuntimeError(
            "Training did not produce a valid model."
        )

    model.load_state_dict(best_state)

    return (
        model,
        parameter_count,
        epochs,
        best_validation_loss
    )


# ============================================================
# 13. GENERATE OUT-OF-SAMPLE PREDICTIONS
# ============================================================

@torch.no_grad()
def generate_predictions(
    model,
    X_test,
    test_metadata,
    device
):

    print("\nGenerating out-of-sample predictions...")

    model.eval()

    predictions = []

    for start in range(0, len(X_test), BATCH_SIZE):

        end = min(
            start + BATCH_SIZE,
            len(X_test)
        )

        xb = torch.from_numpy(
            X_test[start:end]
        ).to(device)

        batch_predictions = model(xb)

        predictions.append(
            batch_predictions.cpu().numpy()
        )

    predictions = np.concatenate(
        predictions
    )

    test_results = test_metadata.copy()

    test_results["prediction"] = predictions

    test_results = test_results.rename(
        columns={
            DATE_COLUMN: "date",
            RETURN_MONTH_COLUMN: "return_month",
            "me_original": "me"
        }
    )

    test_results.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print(
        f"Saved {len(test_results):,} predictions."
    )

    return test_results


# ============================================================
# 14. SAVE MODEL AND SUMMARY
# ============================================================

def save_results(
    model,
    parameter_count,
    epochs,
    validation_loss,
    fit_dates,
    validation_dates,
    missing_fractions,
    X_train,
    X_validation,
    X_test
):

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "predictors": PREDICTORS,
            "hidden_sizes": HIDDEN_SIZES,
            "dropout_rate": 0.10,
            "parameter_count": parameter_count,
            "epochs": epochs,
            "validation_mse": validation_loss,
            "seed": RANDOM_SEED
        },
        MODEL_FILE
    )

    summary = {

        "model": "Five-layer Neural Network",

        "input_file": str(INPUT_FILE),

        "predictors": PREDICTORS,

        "target": TARGET,

        "training_observations": len(X_train),

        "validation_observations": len(X_validation),

        "test_observations": len(X_test),

        "training_start": str(min(fit_dates)),

        "training_end": str(max(fit_dates)),

        "validation_start": str(min(validation_dates)),

        "validation_end": str(max(validation_dates)),

        "test_start": str(CUTOFF_DATE + pd.Timedelta(days=1)),

        "test_end": str(
            pd.to_datetime(
                pd.read_parquet(
                    INPUT_FILE,
                    columns=[DATE_COLUMN]
                )[DATE_COLUMN]
            ).max()
        ),

        "validation_mse": float(validation_loss),

        "parameter_count": int(parameter_count),

        "epochs": int(epochs),

        "batch_size": BATCH_SIZE,

        "learning_rate": LEARNING_RATE,

        "missing_fractions": {
            key: float(value)
            for key, value in missing_fractions.items()
        }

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

    print("\nSaved model and summary.")


# ============================================================
# 15. MAIN
# ============================================================

def main():

    set_seed(RANDOM_SEED)

    device = choose_device()

    print("=" * 60)

    print("NEURAL NETWORK - EMPIRICAL ASSET PRICING")

    print("=" * 60)

    print(f"Input: {INPUT_FILE}")

    print(f"Output: {OUTPUT_FILE}")

    # Load master data.

    df = load_data()

    # Prepare predictors and target.

    df, missing_fractions = prepare_data(df)

    # Create common time split.

    fit_dates, validation_dates = create_splits(df)

    # Rank characteristics.

    df = rank_predictors(df)

    # Create arrays.

    (
        X_train,
        y_train,
        X_validation,
        y_validation,
        X_test,
        test_metadata
    ) = create_arrays(
        df,
        fit_dates,
        validation_dates
    )

    # Train model.

    (
        model,
        parameter_count,
        epochs,
        validation_loss
    ) = train_model(
        X_train,
        y_train,
        X_validation,
        y_validation,
        device
    )

    # Generate predictions.

    generate_predictions(
        model,
        X_test,
        test_metadata,
        device
    )

    # Save model and summary.

    save_results(
        model,
        parameter_count,
        epochs,
        validation_loss,
        fit_dates,
        validation_dates,
        missing_fractions,
        X_train,
        X_validation,
        X_test
    )

    print("\n" + "=" * 60)

    print("NEURAL NETWORK COMPLETED SUCCESSFULLY")

    print("=" * 60)

    print("\nFiles created:")

    print(OUTPUT_FILE)

    print(SUMMARY_FILE)

    print(MODEL_FILE)


if __name__ == "__main__":

    main()
