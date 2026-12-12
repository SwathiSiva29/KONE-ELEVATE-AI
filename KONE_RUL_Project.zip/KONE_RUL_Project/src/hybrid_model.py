# ============================================================
# KONE ELEVATE
# Hybrid Physics + AI Predictive Maintenance Model
# ============================================================

import os
import pickle
import joblib
import numpy as np
import pandas as pd

from src.component_models import (
    rope_rul,
    pulley_rul,
    door_rul,
    MAX_ROPE_LIFE_YEARS,
    MAX_PULLEY_LIFE_YEARS,
    MAX_DOOR_LIFE_YEARS,
    _clip,
)


# ============================================================
# MODEL PATHS
# ============================================================

MODEL_DIR = "models"

ROPE_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "rope_ai_correction_model.pkl",
)

PULLEY_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "pulley_ai_correction_model.pkl",
)

DOOR_MODEL_PATH = os.path.join(
    MODEL_DIR,
    "door_ai_correction_model.pkl",
)


# ============================================================
# MODEL LOADER
# ============================================================

def load_model(path):
    """
    Load a trained AI model.

    joblib is attempted first because sklearn/XGBoost
    pipelines are commonly stored using joblib.

    pickle is used as a fallback for older model files.
    """

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nAI model not found:\n"
            f"{path}\n\n"
            f"Please run:\n"
            f"python -m src.train_component_model"
        )

    # --------------------------------------------------------
    # Attempt 1: joblib
    # --------------------------------------------------------

    try:
        return joblib.load(path)

    except Exception as joblib_error:

        # ----------------------------------------------------
        # Attempt 2: standard pickle
        # ----------------------------------------------------

        try:

            with open(path, "rb") as f:
                return pickle.load(f)

        except Exception as pickle_error:

            raise RuntimeError(
                f"\nUnable to load AI model:\n"
                f"{path}\n\n"
                f"Joblib error:\n"
                f"{joblib_error}\n\n"
                f"Pickle error:\n"
                f"{pickle_error}\n\n"
                f"Please retrain the models using:\n"
                f"python -m src.train_component_model"
            )


# ============================================================
# LOAD TRAINED AI MODELS
# ============================================================

rope_ai_model = load_model(
    ROPE_MODEL_PATH
)

pulley_ai_model = load_model(
    PULLEY_MODEL_PATH
)

door_ai_model = load_model(
    DOOR_MODEL_PATH
)


# ============================================================
# AI CORRECTION
# ============================================================

def predict_ai_correction(
    model,
    features,
):
    """
    Predict AI correction in YEARS.

    The AI target is:

        Actual RUL - Physics RUL

    Therefore:

        negative correction
            -> physics model was optimistic

        positive correction
            -> physics model was conservative

    The returned value is always interpreted as YEARS.
    """

    X = pd.DataFrame(
        [features]
    )

    prediction = model.predict(X)

    correction_years = float(
        np.asarray(prediction)
        .reshape(-1)[0]
    )

    return correction_years


# ============================================================
# ROPE HEALTH
# ============================================================

def calculate_rope_health(
    age_years,
    load_kg,
    speed_mps,
    num_ropes,
    rope_diameter_mm,
):
    """
    Prototype rope-health calibration.

    Intended behavior:

        ~2 years  -> ~99.7%
        ~8 years  -> ~82%
        ~9 years  -> ~75%
        ~10 years -> ~65%
        ~15 years -> near 0%

    This is a prototype visualization/calibration,
    not a certified engineering threshold.
    """

    age_years = float(age_years)
    load_kg = float(load_kg)
    speed_mps = float(speed_mps)
    num_ropes = float(num_ropes)
    rope_diameter_mm = float(
        rope_diameter_mm
    )

    # --------------------------------------------------------
    # Normalize operating conditions
    # --------------------------------------------------------

    load_factor = (
        max(load_kg, 1.0) / 450.0
    )

    rope_count_factor = (
        6.0 / max(num_ropes, 1.0)
    )

    diameter_factor = (
        13.0
        / max(rope_diameter_mm, 1.0)
    ) ** 2

    speed_factor = (
        max(speed_mps, 0.1)
        / 1.5
    )

    # --------------------------------------------------------
    # Combined usage severity
    # --------------------------------------------------------

    usage_factor = (
        load_factor ** 0.35
        * rope_count_factor ** 0.20
        * diameter_factor ** 0.20
        * speed_factor ** 0.15
    )

    # --------------------------------------------------------
    # Non-linear ageing
    # --------------------------------------------------------

    degradation = (
        0.035
        * (age_years ** 3)
        * usage_factor
    )

    health = (
        100.0 - degradation
    )

    return _clip(
        health,
        0.0,
        100.0,
    )


# ============================================================
# GENERIC HEALTH
# ============================================================

def calculate_generic_health(
    hybrid_rul_years,
    nominal_life_years,
):
    """
    Convert remaining hybrid RUL into a percentage.

    Example:

        Hybrid RUL = 6 years
        Nominal life = 12 years

        Health = 50%
    """

    nominal_life_years = max(
        float(nominal_life_years),
        0.01,
    )

    hybrid_rul_years = max(
        float(hybrid_rul_years),
        0.0,
    )

    health = (
        hybrid_rul_years
        / nominal_life_years
    ) * 100.0

    return _clip(
        health,
        0.0,
        100.0,
    )


# ============================================================
# ROPE PREDICTION
# ============================================================

def predict_rope(
    load_kg,
    speed_mps,
    trips_per_day,
    operating_hours_per_day,
    age_years,
    num_ropes,
    rope_diameter_mm,
):
    """
    Complete Rope prediction.

    Returns:

        physics_rul_years
        ai_correction_years
        hybrid_rul_years
        health_percent
    """

    # --------------------------------------------------------
    # 1. PHYSICS RUL
    # --------------------------------------------------------

    physics_rul_years = rope_rul(
        load_kg=load_kg,
        trips_per_day=trips_per_day,
        age_years=age_years,
        num_ropes=num_ropes,
        rope_diameter_mm=rope_diameter_mm,
        speed_mps=speed_mps,
    )

    physics_rul_years = _clip(
        float(physics_rul_years),
        0.0,
        MAX_ROPE_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 2. AI CORRECTION
    # --------------------------------------------------------

    ai_correction_years = predict_ai_correction(
        rope_ai_model,
        {
            "age_years": age_years,
            "load_kg": load_kg,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "operating_hours_per_day":
                operating_hours_per_day,
            "num_ropes": num_ropes,
            "rope_diameter_mm":
                rope_diameter_mm,
        },
    )

    # --------------------------------------------------------
    # 3. HYBRID RUL
    # --------------------------------------------------------

    hybrid_rul_years = (
        physics_rul_years
        + ai_correction_years
    )

    hybrid_rul_years = _clip(
        hybrid_rul_years,
        0.0,
        MAX_ROPE_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 4. HEALTH
    # --------------------------------------------------------

    health_percent = calculate_rope_health(
        age_years=age_years,
        load_kg=load_kg,
        speed_mps=speed_mps,
        num_ropes=num_ropes,
        rope_diameter_mm=rope_diameter_mm,
    )

    # --------------------------------------------------------
    # RETURN EXPLICIT VALUES
    # --------------------------------------------------------

    return {
        "component": "Rope",

        "physics_rul_years":
            float(physics_rul_years),

        "ai_correction_years":
            float(ai_correction_years),

        "hybrid_rul_years":
            float(hybrid_rul_years),

        "health_percent":
            float(health_percent),
    }


# ============================================================
# PULLEY PREDICTION
# ============================================================

def predict_pulley(
    load_kg,
    speed_mps,
    trips_per_day,
    operating_hours_per_day,
    age_years,
    pulley_material,
):
    """
    Complete Pulley prediction.

    Returns:

        physics_rul_years
        ai_correction_years
        hybrid_rul_years
        health_percent
    """

    # --------------------------------------------------------
    # 1. PHYSICS RUL
    # --------------------------------------------------------

    physics_rul_years = pulley_rul(
        load_kg=load_kg,
        speed_mps=speed_mps,
        trips_per_day=trips_per_day,
        age_years=age_years,
        pulley_material=pulley_material,
    )

    physics_rul_years = _clip(
        float(physics_rul_years),
        0.0,
        MAX_PULLEY_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 2. AI CORRECTION
    # --------------------------------------------------------

    ai_correction_years = predict_ai_correction(
        pulley_ai_model,
        {
            "age_years": age_years,
            "load_kg": load_kg,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "operating_hours_per_day":
                operating_hours_per_day,
            "pulley_material":
                pulley_material,
        },
    )

    # --------------------------------------------------------
    # 3. HYBRID RUL
    # --------------------------------------------------------

    hybrid_rul_years = (
        physics_rul_years
        + ai_correction_years
    )

    hybrid_rul_years = _clip(
        hybrid_rul_years,
        0.0,
        MAX_PULLEY_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 4. HEALTH
    # --------------------------------------------------------

    health_percent = calculate_generic_health(
        hybrid_rul_years,
        MAX_PULLEY_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {
        "component": "Pulley",

        "physics_rul_years":
            float(physics_rul_years),

        "ai_correction_years":
            float(ai_correction_years),

        "hybrid_rul_years":
            float(hybrid_rul_years),

        "health_percent":
            float(health_percent),
    }


# ============================================================
# DOOR PREDICTION
# ============================================================

def predict_door(
    speed_mps,
    trips_per_day,
    door_cycles_per_day,
    operating_hours_per_day,
    age_years,
    door_roller_material,
    door_guide_shoe_material,
    door_operator_belt_material,
):
    """
    Complete Door prediction.

    Returns:

        physics_rul_years
        ai_correction_years
        hybrid_rul_years
        health_percent
    """

    # --------------------------------------------------------
    # 1. PHYSICS RUL
    # --------------------------------------------------------

    physics_rul_years = door_rul(
    speed_mps=speed_mps,
    door_cycles_per_day=door_cycles_per_day,
    age_years=age_years,
    door_roller_material=door_roller_material,
    door_guide_shoe_material=door_guide_shoe_material,
    door_operator_belt_material=door_operator_belt_material,
)

    physics_rul_years = _clip(
        float(physics_rul_years),
        0.0,
        MAX_DOOR_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 2. AI CORRECTION
    # --------------------------------------------------------

    ai_correction_years = predict_ai_correction(
        door_ai_model,
        {
            "age_years": age_years,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "door_cycles_per_day":
                door_cycles_per_day,
            "operating_hours_per_day":
                operating_hours_per_day,
            "door_roller_material":
                door_roller_material,
            "door_guide_shoe_material":
                door_guide_shoe_material,
            "door_operator_belt_material":
                door_operator_belt_material,
        },
    )

    # --------------------------------------------------------
    # 3. HYBRID RUL
    # --------------------------------------------------------

    hybrid_rul_years = (
        physics_rul_years
        + ai_correction_years
    )

    hybrid_rul_years = _clip(
        hybrid_rul_years,
        0.0,
        MAX_DOOR_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # 4. HEALTH
    # --------------------------------------------------------

    health_percent = calculate_generic_health(
        hybrid_rul_years,
        MAX_DOOR_LIFE_YEARS,
    )

    # --------------------------------------------------------
    # RETURN
    # --------------------------------------------------------

    return {
        "component": "Door",

        "physics_rul_years":
            float(physics_rul_years),

        "ai_correction_years":
            float(ai_correction_years),

        "hybrid_rul_years":
            float(hybrid_rul_years),

        "health_percent":
            float(health_percent),
    }