
import os
import pandas as pd
import numpy as np
import xgboost as xgb

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 60)
print("       KONE ELEVATE - AI MODEL EVALUATION")
print("=" * 60)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

DATA_PATH = "data/elevator_data.csv"
MODEL_PATH = "models/component_xgboost_model.json"

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")

data = pd.read_csv(DATA_PATH)

print(f"\nDataset loaded: {len(data)} rows")

# --------------------------------------------------
# 2. Component mapping
# --------------------------------------------------

component_map = {
    "Rope": 0,
    "Pulley": 1,
    "Bearing": 2,
    "Traction": 3
}

component_factors = {
    "Rope": 1.00,
    "Pulley": 1.20,
    "Bearing": 1.40,
    "Traction": 1.30
}

# --------------------------------------------------
# 3. Generate evaluation targets
# --------------------------------------------------

all_data = []

for component, code in component_map.items():

    temp = data.copy()
    temp["component_code"] = code

    factor = component_factors[component]

    usage_effect = (
        25 * (temp["load_kg"] / 800)
        + 20 * (temp["trips_per_day"] / 350)
        + 15 * (temp["operating_hours"] / 18)
        + 20 * temp["load_variation"]
        + 15 * (temp["component_age_years"] / 10)
    )

    # Synthetic actual RUL target
    temp["component_actual_rul"] = (
        temp["physics_rul_days"] - factor * usage_effect
    )

    # Reproducible noise, matching the training logic
    np.random.seed(42)
    noise = np.random.normal(0, 3, len(temp))

    temp["component_actual_rul"] += noise

    # Residual target = actual RUL - physics RUL
    temp["component_residual"] = (
        temp["component_actual_rul"] - temp["physics_rul_days"]
    )

    all_data.append(temp)

full_data = pd.concat(all_data, ignore_index=True)

# --------------------------------------------------
# 4. Prepare EXACT model features
# --------------------------------------------------

# These must match the saved model's training features
features = [
    "load_kg",
    "speed_mps",
    "trips_per_day",
    "door_cycles",
    "operating_hours",
    "component_age_years",
    "load_variation",
    "physics_rul_component",
    "component_code"
]

# Create component-specific physics RUL feature.
# For this evaluation dataset, the available physics RUL
# column is physics_rul_days.
full_data["physics_rul_component"] = full_data["physics_rul_days"]

# Check required columns
missing = [col for col in features if col not in full_data.columns]

if missing:
    raise ValueError(
        f"Missing required model features: {missing}\n"
        "Check the dataset and training feature-generation code."
    )

X = full_data[features]
y = full_data["component_residual"]

# --------------------------------------------------
# 5. Train-test split
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print(f"Total component samples : {len(full_data)}")
print(f"Training samples        : {len(X_train)}")
print(f"Testing samples         : {len(X_test)}")

# --------------------------------------------------
# 6. Load saved XGBoost model
# --------------------------------------------------

model = xgb.XGBRegressor()
model.load_model(MODEL_PATH)

# Verify feature compatibility
expected_features = model.get_booster().feature_names

if expected_features is not None and features != expected_features:
    raise ValueError(
        "Feature order mismatch!\n"
        f"Model expects: {expected_features}\n"
        f"Evaluation has: {features}"
    )

# --------------------------------------------------
# 7. Predict AI residual and hybrid RUL
# --------------------------------------------------

predicted_residual = model.predict(X_test)

# Actual residual target
actual_residual = y_test.to_numpy()

# Physics RUL for test samples
physics_rul = X_test["physics_rul_component"].to_numpy()

# Actual synthetic RUL
actual_rul = (
    physics_rul + actual_residual
)

# Hybrid RUL = Physics RUL + AI-predicted residual
hybrid_rul = (
    physics_rul + predicted_residual
)

# Keep RUL within the prototype's 0-1000 day range
actual_rul = np.clip(actual_rul, 0, 1000)
hybrid_rul = np.clip(hybrid_rul, 0, 1000)

# --------------------------------------------------
# 8. Evaluate residual prediction
# --------------------------------------------------

residual_mae = mean_absolute_error(
    actual_residual, predicted_residual
)

residual_rmse = np.sqrt(
    mean_squared_error(actual_residual, predicted_residual)
)

residual_r2 = r2_score(
    actual_residual, predicted_residual
)

# --------------------------------------------------
# 9. Evaluate hybrid RUL prediction
# --------------------------------------------------

hybrid_mae = mean_absolute_error(
    actual_rul, hybrid_rul
)

hybrid_rmse = np.sqrt(
    mean_squared_error(actual_rul, hybrid_rul)
)

hybrid_r2 = r2_score(
    actual_rul, hybrid_rul
)

# Physics-only baseline for comparison
physics_mae = mean_absolute_error(
    actual_rul, physics_rul
)

# --------------------------------------------------
# 10. Display evaluation report
# --------------------------------------------------

print("\n" + "=" * 60)
print("             AI RESIDUAL MODEL")
print("=" * 60)

print(f"Residual MAE  : {residual_mae:.2f} days")
print(f"Residual RMSE : {residual_rmse:.2f} days")
print(f"Residual R²   : {residual_r2:.3f}")

print("\n" + "=" * 60)
print("             HYBRID RUL MODEL")
print("=" * 60)

print(f"Hybrid MAE    : {hybrid_mae:.2f} days")
print(f"Hybrid RMSE   : {hybrid_rmse:.2f} days")
print(f"Hybrid R²     : {hybrid_r2:.3f}")

print("\n" + "=" * 60)
print("             BASELINE COMPARISON")
print("=" * 60)

print(f"Physics-only MAE : {physics_mae:.2f} days")
print(f"Hybrid model MAE : {hybrid_mae:.2f} days")

if hybrid_mae < physics_mae:
    print("Hybrid MAE is lower than physics-only MAE.")
elif hybrid_mae > physics_mae:
    print("Physics-only MAE is lower than hybrid MAE.")
else:
    print("Both models have equal MAE.")

print("\nNOTE:")
print("Evaluation uses synthetic data and generated RUL targets.")
print("These metrics do NOT represent validated real-world accuracy.")

print("\nEvaluation completed successfully!")
print("=" * 60)