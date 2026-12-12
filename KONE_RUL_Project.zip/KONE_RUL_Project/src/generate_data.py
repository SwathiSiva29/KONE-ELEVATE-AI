import os
import random
import pandas as pd

from src.component_models import (
    rope_rul,
    pulley_rul,
    door_rul,
)

random.seed(42)

OUTPUT_FILE = "data/elevator_data.csv"
ROWS_PER_COMPONENT = 1200

# Manual AI correction in years
MANUAL_CORRECTION_YEARS = 0.30


def clamp(value, minimum, maximum):
    return max(minimum, min(value, maximum))


def add_noise(value, std):
    return value + random.gauss(0, std)


# ============================================================
# ROPE DATA
# ============================================================

def generate_rope_data():
    rows = []

    for day in range(1, ROWS_PER_COMPONENT + 1):

        # Rope age: 0.5 years -> 20 years
        age_years = 0.5 + (day - 1) * (19.5 / (ROWS_PER_COMPONENT - 1))

        load_kg = clamp(
            add_noise(450, 45),
            300,
            650
        )

        speed_mps = clamp(
            add_noise(1.5, 0.12),
            1.2,
            1.9
        )

        trips_per_day = int(
            clamp(
                add_noise(225, 35),
                100,
                350
            )
        )

        operating_hours_per_day = clamp(
            add_noise(12, 1.5),
            6,
            18
        )

        num_ropes = random.choice([4, 6, 8])

        rope_diameter_mm = random.choice(
            [10, 11, 12, 13, 14, 16]
        )

        physics_rul = rope_rul(
            load_kg=load_kg,
            trips_per_day=trips_per_day,
            age_years=age_years,
            num_ropes=num_ropes,
            rope_diameter_mm=rope_diameter_mm,
            speed_mps=speed_mps
        )

        # Manual correction + small natural variation
        residual = (
            -MANUAL_CORRECTION_YEARS
            + random.gauss(0, 0.08)
        )

        actual_rul = clamp(
            physics_rul + residual,
            0.05,
            15
        )

        ai_correction_target = actual_rul - physics_rul

        rows.append({
            "component": "rope",
            "day": day,
            "age_years": age_years,
            "load_kg": load_kg,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "door_cycles_per_day": None,
            "operating_hours_per_day": operating_hours_per_day,

            "num_ropes": num_ropes,
            "rope_diameter_mm": rope_diameter_mm,

            "pulley_material": None,

            "door_roller_material": None,
            "door_guide_shoe_material": None,
            "door_operator_belt_material": None,

            "physics_rul_years": physics_rul,
            "actual_rul_years": actual_rul,
            "ai_correction_target_years": ai_correction_target
        })

    return rows


# ============================================================
# PULLEY DATA
# ============================================================

def generate_pulley_data():
    rows = []

    for day in range(1, ROWS_PER_COMPONENT + 1):

        # Pulley age: 0.5 years -> 20 years
        age_years = 0.5 + (day - 1) * (19.5 / (ROWS_PER_COMPONENT - 1))

        load_kg = clamp(
            add_noise(450, 45),
            300,
            650
        )

        speed_mps = clamp(
            add_noise(1.5, 0.12),
            1.2,
            1.9
        )

        trips_per_day = int(
            clamp(
                add_noise(225, 35),
                100,
                350
            )
        )

        operating_hours_per_day = clamp(
            add_noise(12, 1.5),
            6,
            18
        )

        pulley_material = random.choice([
            "cast_iron",
            "ductile_iron",
            "alloy_steel"
        ])

        physics_rul = pulley_rul(
            load_kg=load_kg,
            trips_per_day=trips_per_day,
            age_years=age_years,
            pulley_material=pulley_material,
            speed_mps=speed_mps,
            rope_diameter_mm=13.0
        )

        # Manual correction + small natural variation
        residual = (
            -MANUAL_CORRECTION_YEARS
            + random.gauss(0, 0.07)
        )

        actual_rul = clamp(
            physics_rul + residual,
            0.05,
            12
        )

        ai_correction_target = actual_rul - physics_rul

        rows.append({
            "component": "pulley",
            "day": day,
            "age_years": age_years,
            "load_kg": load_kg,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "door_cycles_per_day": None,
            "operating_hours_per_day": operating_hours_per_day,

            "num_ropes": None,
            "rope_diameter_mm": None,

            "pulley_material": pulley_material,

            "door_roller_material": None,
            "door_guide_shoe_material": None,
            "door_operator_belt_material": None,

            "physics_rul_years": physics_rul,
            "actual_rul_years": actual_rul,
            "ai_correction_target_years": ai_correction_target
        })

    return rows


# ============================================================
# DOOR DATA
# ============================================================

def generate_door_data():
    rows = []

    for day in range(1, ROWS_PER_COMPONENT + 1):

        # Door age: 0.5 years -> 20 years
        age_years = 0.5 + (day - 1) * (19.5 / (ROWS_PER_COMPONENT - 1))

        load_kg = clamp(
            add_noise(450, 45),
            300,
            650
        )

        speed_mps = clamp(
            add_noise(1.5, 0.12),
            1.2,
            1.9
        )

        trips_per_day = int(
            clamp(
                add_noise(225, 35),
                100,
                350
            )
        )

        door_cycles_per_day = trips_per_day * 2

        operating_hours_per_day = clamp(
            add_noise(12, 1.5),
            6,
            18
        )

        door_roller_material = "nylon"
        door_guide_shoe_material = "nylon"
        door_operator_belt_material = "polyurethane"

        physics_rul = door_rul(
            door_cycles_per_day=door_cycles_per_day,
            age_years=age_years,
            door_roller_material=door_roller_material,
            door_guide_shoe_material=door_guide_shoe_material,
            door_operator_belt_material=door_operator_belt_material,
            speed_mps=speed_mps
        )

        # Manual correction + small natural variation
        residual = (
            -MANUAL_CORRECTION_YEARS
            + random.gauss(0, 0.06)
        )

        actual_rul = clamp(
            physics_rul + residual,
            0.05,
            8
        )

        ai_correction_target = actual_rul - physics_rul

        rows.append({
            "component": "door",
            "day": day,
            "age_years": age_years,
            "load_kg": load_kg,
            "speed_mps": speed_mps,
            "trips_per_day": trips_per_day,
            "door_cycles_per_day": door_cycles_per_day,
            "operating_hours_per_day": operating_hours_per_day,

            "num_ropes": None,
            "rope_diameter_mm": None,

            "pulley_material": None,

            "door_roller_material": door_roller_material,
            "door_guide_shoe_material": door_guide_shoe_material,
            "door_operator_belt_material": door_operator_belt_material,

            "physics_rul_years": physics_rul,
            "actual_rul_years": actual_rul,
            "ai_correction_target_years": ai_correction_target
        })

    return rows


# ============================================================
# MAIN
# ============================================================

def main():

    os.makedirs(
        os.path.dirname(OUTPUT_FILE),
        exist_ok=True
    )

    rope_rows = generate_rope_data()
    pulley_rows = generate_pulley_data()
    door_rows = generate_door_data()

    all_rows = (
        rope_rows
        + pulley_rows
        + door_rows
    )

    df = pd.DataFrame(all_rows)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("=" * 60)
    print("KONE ELEVATE DATASET GENERATED")
    print("=" * 60)

    print(f"Output file: {OUTPUT_FILE}")
    print(f"Total rows: {len(df)}")

    print("\nRows by component:")
    print(df["component"].value_counts())

    print("\nAge range:")
    print(
        f"Minimum age: {df['age_years'].min():.2f} years"
    )
    print(
        f"Maximum age: {df['age_years'].max():.2f} years"
    )

    print("\nManual correction:")
    print(
        f"{MANUAL_CORRECTION_YEARS:.2f} years"
    )

    print("\nDataset generation completed successfully.")


if __name__ == "__main__":
    main()