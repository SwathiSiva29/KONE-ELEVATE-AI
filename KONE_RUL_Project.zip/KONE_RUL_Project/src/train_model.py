import pandas as pd

from xgboost import XGBRegressor

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import numpy as np


# --------------------------------
# 1. LOAD DATA
# --------------------------------

data = pd.read_csv("data/elevator_data.csv")

print("Dataset loaded!")
print("Number of rows:", len(data))


# --------------------------------
# 2. SELECT FEATURES
# --------------------------------

features = [
    "load_kg",
    "speed_mps",
    "trips_per_day",
    "door_cycles",
    "operating_hours",
    "component_age_years",
    "load_variation",
    "fatigue_damage",
    "physics_rul_days"
]

X = data[features]

# AI target
y = data["residual"]


# --------------------------------
# 3. SPLIT DATA
# --------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))


# --------------------------------
# 4. CREATE XGBOOST MODEL
# --------------------------------

model = XGBRegressor(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    random_state=42
)


# --------------------------------
# 5. TRAIN MODEL
# --------------------------------

print("\nTraining XGBoost model...")

model.fit(X_train, y_train)

print("Training completed!")
# Save the trained AI model
model.save_model("models/xgboost_residual_model.json")

print("AI model saved successfully!")


# --------------------------------
# 6. MAKE PREDICTIONS
# --------------------------------

predictions = model.predict(X_test)


# --------------------------------
# 7. EVALUATE MODEL
# --------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)


print("\nModel Performance")
print("-------------------------")

print("MAE :", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2  :", round(r2, 3))


# --------------------------------
# 8. SHOW SAMPLE PREDICTIONS
# --------------------------------

print("\nSample predictions:")

for actual, predicted in zip(
    y_test.values[:5],
    predictions[:5]
):
    print(
        "Actual residual:",
        round(actual, 2),
        "| Predicted:",
        round(predicted, 2)
    )