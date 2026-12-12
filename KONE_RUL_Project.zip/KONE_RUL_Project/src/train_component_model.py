import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# KONE ELEVATE
# AI CORRECTION MODEL
#
# Target:
#     Actual RUL - Physics RUL
#
# Final:
#     Hybrid RUL = Physics RUL + AI Correction
# ============================================================


# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_FILE = os.path.join(
    PROJECT_ROOT,
    "data",
    "elevator_data.csv"
)

MODEL_DIR = os.path.join(
    PROJECT_ROOT,
    "models"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# ------------------------------------------------------------
# LOAD DATA
# ------------------------------------------------------------

df = pd.read_csv(DATA_FILE)

print("\nDataset loaded:")
print(df.shape)


# ------------------------------------------------------------
# COMPONENT CONFIGURATION
# ------------------------------------------------------------

component_features = {

    "rope": {
        "numeric": [
            "age_years",
            "load_kg",
            "speed_mps",
            "trips_per_day",
            "operating_hours_per_day",
            "num_ropes",
            "rope_diameter_mm"
        ],
        "categorical": []
    },

    "pulley": {
        "numeric": [
            "age_years",
            "load_kg",
            "speed_mps",
            "trips_per_day",
            "operating_hours_per_day"
        ],
        "categorical": [
            "pulley_material"
        ]
    },

    "door": {
        "numeric": [
            "age_years",
            "speed_mps",
            "trips_per_day",
            "door_cycles_per_day",
            "operating_hours_per_day"
        ],
        "categorical": [
            "door_roller_material",
            "door_guide_shoe_material",
            "door_operator_belt_material"
        ]
    }
}


TARGET = "ai_correction_target_years"


# ------------------------------------------------------------
# TRAIN ONE MODEL PER COMPONENT
# ------------------------------------------------------------

for component, config in component_features.items():

    print("\n" + "=" * 60)
    print(f"Training AI correction model: {component.upper()}")
    print("=" * 60)

    component_df = df[
        df["component"] == component
    ].copy()

    numeric_features = config["numeric"]
    categorical_features = config["categorical"]

    features = numeric_features + categorical_features

    X = component_df[features]
    y = component_df[TARGET]

    print(f"Records: {len(component_df)}")
    print(f"Features: {features}")

    # --------------------------------------------------------
    # NUMERIC PREPROCESSING
    # --------------------------------------------------------

    numeric_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    # --------------------------------------------------------
    # CATEGORICAL PREPROCESSING
    # --------------------------------------------------------

    categorical_transformer = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore"
                )
            )
        ]
    )

    # --------------------------------------------------------
    # PREPROCESSOR
    # --------------------------------------------------------

    transformers = [
        (
            "num",
            numeric_transformer,
            numeric_features
        )
    ]

    if categorical_features:

        transformers.append(
            (
                "cat",
                categorical_transformer,
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    # --------------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------------

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            )
        ]
    )

    # --------------------------------------------------------
    # TRAIN / TEST SPLIT
    # --------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    pipeline.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    predictions = pipeline.predict(X_test)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = mse ** 0.5

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nModel performance:")
    print(f"MAE  : {mae:.4f} years")
    print(f"RMSE : {rmse:.4f} years")
    print(f"R²   : {r2:.4f}")

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------

    model_file = os.path.join(
        MODEL_DIR,
        f"{component}_ai_correction_model.pkl"
    )

    joblib.dump(
        pipeline,
        model_file
    )

    print("\nModel saved:")
    print(model_file)


print("\n" + "=" * 60)
print("ALL COMPONENT AI MODELS TRAINED SUCCESSFULLY")
print("=" * 60)