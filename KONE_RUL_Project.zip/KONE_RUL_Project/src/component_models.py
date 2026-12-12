import math


DAYS_PER_YEAR = 365


# ============================================================
# NOMINAL / REFERENCE LIVES
# ============================================================

MAX_ROPE_LIFE_YEARS = 15.0
MAX_PULLEY_LIFE_YEARS = 12.0
MAX_DOOR_LIFE_YEARS = 8.0


# ============================================================
# HELPER
# ============================================================

def _clip(value, minimum, maximum):
    return max(minimum, min(value, maximum))


# ============================================================
# ROPE MODEL
# ============================================================

def rope_fatigue_cycles(
    load_kg,
    num_ropes,
    rope_diameter_mm
):
    """
    Prototype S-N fatigue model for elevator rope.

    This is a simplified demonstration model.
    It is NOT a KONE-certified engineering formula.
    """

    N_REF = 2_000_000
    SIGMA_REF = 1.0
    M = 5.0

    load_ref = 450.0
    ropes_ref = 6.0
    diameter_ref = 13.0

    load_factor = load_kg / load_ref

    rope_count_factor = ropes_ref / max(
        float(num_ropes),
        1.0
    )

    diameter_factor = (
        diameter_ref /
        max(float(rope_diameter_mm), 1.0)
    ) ** 2

    sigma_a = (
        load_factor
        * rope_count_factor
        * diameter_factor
    )

    sigma_a = max(sigma_a, 0.05)

    Nf = N_REF * (
        SIGMA_REF / sigma_a
    ) ** M

    return max(Nf, 1000.0)


def rope_rul(
    load_kg,
    trips_per_day,
    age_years,
    num_ropes,
    rope_diameter_mm,
    speed_mps=1.5
):
    """
    Rope RUL model.

    Uses:
    1. S-N fatigue relationship
    2. Miner's-rule style cumulative damage
    3. 15-year reference life

    The age contribution is intentionally softened for
    early life so that a 1-3 year rope remains in a
    healthy condition in the prototype.
    """

    age_years = _clip(
        float(age_years),
        0.0,
        MAX_ROPE_LIFE_YEARS
    )

    trips_per_day = max(
        float(trips_per_day),
        1.0
    )

    speed_mps = max(
        float(speed_mps),
        0.1
    )

    # --------------------------------------------------------
    # FATIGUE BASE
    # --------------------------------------------------------

    Nf = rope_fatigue_cycles(
        load_kg=load_kg,
        num_ropes=num_ropes,
        rope_diameter_mm=rope_diameter_mm
    )

    daily_cycles = trips_per_day * 2.0

    speed_factor = math.sqrt(
        speed_mps / 1.5
    )

    effective_Nf = Nf / speed_factor

    damage_per_day = (
        daily_cycles /
        max(effective_Nf, 1.0)
    )

    # --------------------------------------------------------
    # NON-LINEAR AGEING
    # --------------------------------------------------------
    #
    # Early-life degradation is intentionally small.
    #
    # 2 years  -> very small ageing contribution
    # 8 years  -> degradation becomes visible
    # 10 years -> significant degradation
    # 15 years -> end of reference life
    #
    # This is a prototype calibration curve.
    #

    age_ratio = (
        age_years /
        MAX_ROPE_LIFE_YEARS
    )

    ageing_multiplier = (
        age_ratio ** 2.5
    )

    effective_age_years = (
        ageing_multiplier *
        MAX_ROPE_LIFE_YEARS
    )

    effective_age_days = (
        effective_age_years *
        DAYS_PER_YEAR
    )

    cumulative_damage = (
        effective_age_days *
        damage_per_day
    )

    # --------------------------------------------------------
    # REMAINING RUL
    # --------------------------------------------------------

    if damage_per_day <= 0:
        rul_years = MAX_ROPE_LIFE_YEARS

    elif cumulative_damage >= 1.0:

        rul_years = 0.05

    else:

        remaining_damage = (
            1.0 -
            cumulative_damage
        )

        remaining_days = (
            remaining_damage /
            damage_per_day
        )

        rul_years = (
            remaining_days /
            DAYS_PER_YEAR
        )

    # Never allow the model to exceed the
    # prototype reference life.
    rul_years = _clip(
        rul_years,
        0.05,
        MAX_ROPE_LIFE_YEARS
    )

    return rul_years


# ============================================================
# PULLEY MODEL
# ============================================================

def pulley_groove_wear_rate(
    load_kg,
    trips_per_day,
    pulley_material,
    rope_diameter_mm=13.0
):
    """
    Prototype Archard-inspired pulley groove wear model.
    """

    wear_coefficient = 1e-9

    hardness_factor = {
        "cast_iron": 1.00,
        "ductile_iron": 1.20,
        "alloy_steel": 1.50
    }

    material_factor = hardness_factor.get(
        pulley_material,
        1.00
    )

    normal_load_N = (
        load_kg *
        9.81
    )

    cycles_per_day = (
        trips_per_day *
        2.0
    )

    travel_per_cycle_m = 10.0

    sliding_distance_per_day = (
        cycles_per_day *
        travel_per_cycle_m
    )

    base_hardness = 1e8

    hardness = (
        base_hardness *
        material_factor
    )

    rope_diameter_m = (
        rope_diameter_mm /
        1000.0
    )

    groove_width_m = max(
        0.005,
        0.60 *
        rope_diameter_m
    )

    groove_contact_length_m = 0.05

    groove_area_m2 = (
        groove_width_m *
        groove_contact_length_m
    )

    wear_volume_m3 = (
        wear_coefficient *
        normal_load_N *
        sliding_distance_per_day /
        hardness
    )

    groove_depth_m = (
        wear_volume_m3 /
        groove_area_m2
    )

    groove_depth_mm = (
        groove_depth_m *
        1000.0
    )

    return groove_depth_mm


def pulley_rul(
    load_kg,
    trips_per_day,
    age_years,
    pulley_material,
    speed_mps=1.5,
    rope_diameter_mm=13.0
):
    """
    Prototype pulley groove wear RUL.
    """

    MAX_GROOVE_WEAR_MM = 2.0

    wear_rate = pulley_groove_wear_rate(
        load_kg=load_kg,
        trips_per_day=trips_per_day,
        pulley_material=pulley_material,
        rope_diameter_mm=rope_diameter_mm
    )

    speed_factor = math.sqrt(
        speed_mps / 1.5
    )

    effective_wear_rate = (
        wear_rate *
        speed_factor
    )

    age_days = (
        float(age_years) *
        DAYS_PER_YEAR
    )

    accumulated_wear = (
        effective_wear_rate *
        age_days
    )

    remaining_wear = (
        MAX_GROOVE_WEAR_MM -
        accumulated_wear
    )

    if effective_wear_rate <= 0:

        rul_years = MAX_PULLEY_LIFE_YEARS

    elif remaining_wear <= 0:

        rul_years = 0.05

    else:

        remaining_days = (
            remaining_wear /
            effective_wear_rate
        )

        rul_years = (
            remaining_days /
            DAYS_PER_YEAR
        )

    rul_years = _clip(
        rul_years,
        0.05,
        MAX_PULLEY_LIFE_YEARS
    )

    return rul_years


# ============================================================
# DOOR MODEL
# ============================================================

def door_rul(
    door_cycles_per_day,
    age_years,
    door_roller_material="nylon",
    door_guide_shoe_material="nylon",
    door_operator_belt_material="polyurethane",
    speed_mps=1.5
):
    """
    Prototype cycle-based door degradation model.
    """

    reference_cycles = 450.0
    reference_speed = 1.5

    cycle_factor = (
        door_cycles_per_day /
        reference_cycles
    )

    speed_factor = (
        speed_mps /
        reference_speed
    )

    severity = (
        0.70 * cycle_factor
        + 0.20 * speed_factor
        + 0.10
    )

    roller_material_factor = {
        "nylon": 1.0
    }

    guide_material_factor = {
        "nylon": 1.0
    }

    belt_material_factor = {
        "polyurethane": 1.0
    }

    roller_factor = (
        roller_material_factor.get(
            door_roller_material,
            1.0
        )
    )

    guide_factor = (
        guide_material_factor.get(
            door_guide_shoe_material,
            1.0
        )
    )

    belt_factor = (
        belt_material_factor.get(
            door_operator_belt_material,
            1.0
        )
    )

    roller_life = (
        8.0 /
        (
            1.0 +
            severity *
            roller_factor
        )
    )

    guide_life = (
        8.0 /
        (
            1.0 +
            0.9 *
            severity *
            guide_factor
        )
    )

    belt_life = (
        8.0 /
        (
            1.0 +
            1.1 *
            severity *
            belt_factor
        )
    )

    effective_life = min(
        roller_life,
        guide_life,
        belt_life
    )

    rul_years = (
        effective_life -
        float(age_years)
    )

    rul_years = _clip(
        rul_years,
        0.05,
        MAX_DOOR_LIFE_YEARS
    )

    return rul_years


# ============================================================
# DISPATCHER
# ============================================================

def calculate_physics_rul(
    component,
    **kwargs
):
    component = component.lower()

    if component == "rope":

        return rope_rul(
            **kwargs
        )

    elif component == "pulley":

        return pulley_rul(
            **kwargs
        )

    elif component == "door":

        return door_rul(
            **kwargs
        )

    else:

        raise ValueError(
            f"Unknown component: {component}"
        )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    rope = rope_rul(
        load_kg=450,
        trips_per_day=225,
        age_years=2,
        num_ropes=6,
        rope_diameter_mm=13,
        speed_mps=1.5
    )

    pulley = pulley_rul(
        load_kg=450,
        trips_per_day=225,
        age_years=2,
        pulley_material="cast_iron",
        speed_mps=1.5,
        rope_diameter_mm=13
    )

    door = door_rul(
        door_cycles_per_day=450,
        age_years=2,
        door_roller_material="nylon",
        door_guide_shoe_material="nylon",
        door_operator_belt_material="polyurethane",
        speed_mps=1.5
    )

    print(
        f"Rope RUL  : {rope:.2f} years"
    )

    print(
        f"Pulley RUL: {pulley:.2f} years"
    )

    print(
        f"Door RUL  : {door:.2f} years"
    )