
# ============================================================
# KONE ELEVATE
# Hybrid Physics + AI Predictive Maintenance Dashboard
# ============================================================

import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.hybrid_model import (
    predict_rope,
    predict_pulley,
)


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = "data/elevator_data.csv"

DAYS_PER_YEAR = 365

STEP_SECONDS = 5

ROPE_MAX_LIFE_YEARS = 15.0
PULLEY_MAX_LIFE_YEARS = 12.0


# ============================================================
# PAGE
# ============================================================

st.set_page_config(
    page_title="KONE Elevate",
    page_icon="🏢",
    layout="wide",
)


# ============================================================
# TITLE
# ============================================================

st.title("🏢 KONE Elevate")
st.subheader(
    "Hybrid Physics + AI Predictive Maintenance"
)


# ============================================================
# DATA
# ============================================================

@st.cache_data(show_spinner=False)
def load_data():

    df = pd.read_csv(DATA_PATH)

    df["component"] = (
        df["component"]
        .astype(str)
        .str.lower()
        .str.strip()
    )

    df = df.sort_values(
        ["day", "component"]
    ).reset_index(drop=True)

    return df


try:

    df = load_data()

except Exception as e:

    st.error("Unable to load elevator dataset.")

    st.code(
        f"{type(e).__name__}: {e}"
    )

    st.stop()


if df.empty:

    st.error("The elevator dataset is empty.")

    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "running" not in st.session_state:
    st.session_state.running = False


if "day_index" not in st.session_state:
    st.session_state.day_index = int(
        df["day"].min()
    )


MIN_DAY = int(df["day"].min())
MAX_DAY = int(df["day"].max())


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_float(value, default=0.0):

    try:
        value = float(value)

        if pd.isna(value):
            return default

        return value

    except Exception:

        return default


def years_to_days(years):

    return int(
        round(
            safe_float(years) * DAYS_PER_YEAR
        )
    )


def signed_days(years):

    days = years_to_days(years)

    if days > 0:
        return f"+{days:,} days"

    if days < 0:
        return f"{days:,} days"

    return "0 days"


def get_risk(health):

    health = safe_float(health)

    if health >= 70:
        return "LOW"

    if health >= 30:
        return "MEDIUM"

    return "HIGH"


def risk_icon(risk):

    if risk == "LOW":
        return "🟢"

    if risk == "MEDIUM":
        return "🟡"

    return "🔴"


# ============================================================
# SECTION 1
# SIMULATION CONTROL
# ============================================================

st.header("1. Simulation Control")

col1, col2, col3, col4 = st.columns(
    [1, 1, 1, 4]
)


with col1:

    if st.button(
        "▶ Start",
        use_container_width=True,
    ):

        st.session_state.running = True


with col2:

    if st.button(
        "⏸ Pause",
        use_container_width=True,
    ):

        st.session_state.running = False


with col3:

    if st.button(
        "↻ Reset",
        use_container_width=True,
    ):

        st.session_state.running = False

        st.session_state.day_index = MIN_DAY


with col4:

    current_progress = (
        st.session_state.day_index - MIN_DAY
    ) / max(
        MAX_DAY - MIN_DAY,
        1,
    )

    st.progress(
        max(
            0.0,
            min(
                current_progress,
                1.0,
            ),
        )
    )


st.write(
    f"Simulation Day: "
    f"**{st.session_state.day_index} / {MAX_DAY}**"
)


# ============================================================
# SECTION 2
# SYSTEM CONFIGURATION (LEFT SIDEBAR)
# ============================================================

with st.sidebar:

    st.header("2. System Configuration")

    # ========================================================
    # ROPE CONFIGURATION
    # ========================================================

    st.subheader("🪢 Rope")

    rope_num = st.selectbox(
        "Number of ropes",
        [4, 6, 8],
        index=1,
    )

    rope_diameter = st.selectbox(
        "Rope diameter (mm)",
        [10, 11, 12, 13, 14, 16],
        index=3,
    )

    rope_age = st.slider(
        "Rope age (years)",
        0.5,
        15.0,
        2.0,
        0.5,
    )

    # ========================================================
    # PULLEY CONFIGURATION
    # ========================================================

    st.subheader("⚙️ Pulley")

    pulley_material = st.selectbox(
        "Pulley material",
        [
            "cast_iron",
            "ductile_iron",
            "alloy_steel",
        ],
    )

    pulley_age = st.slider(
        "Pulley age (years)",
        0.5,
        12.0,
        2.0,
        0.5,
    )


# ============================================================
# CURRENT SIMULATION DATA
# ============================================================

current_day = st.session_state.day_index

day_data = df[
    df["day"] == current_day
].copy()


if day_data.empty:

    current_day = MIN_DAY

    st.session_state.day_index = MIN_DAY

    day_data = df[
        df["day"] == MIN_DAY
    ].copy()


# ============================================================
# TELEMETRY SOURCE
# ============================================================

rope_data = day_data[
    day_data["component"] == "rope"
]


if not rope_data.empty:

    telemetry = rope_data.iloc[0]

else:

    telemetry = day_data.iloc[0]


load_kg = safe_float(
    telemetry["load_kg"]
)

speed_mps = safe_float(
    telemetry["speed_mps"]
)

trips_per_day = safe_float(
    telemetry["trips_per_day"]
)

operating_hours = safe_float(
    telemetry["operating_hours_per_day"]
)


# ============================================================
# MODEL PREDICTIONS
# ============================================================

try:

    rope_prediction = predict_rope(
        load_kg=load_kg,
        speed_mps=speed_mps,
        trips_per_day=trips_per_day,
        operating_hours_per_day=operating_hours,
        age_years=rope_age,
        num_ropes=rope_num,
        rope_diameter_mm=rope_diameter,
    )


    pulley_prediction = predict_pulley(
        load_kg=load_kg,
        speed_mps=speed_mps,
        trips_per_day=trips_per_day,
        operating_hours_per_day=operating_hours,
        age_years=pulley_age,
        pulley_material=pulley_material,
    )


except Exception as e:

    st.error("Prediction model error.")

    st.code(
        f"{type(e).__name__}: {e}"
    )

    st.stop()


# ============================================================
# EXPLICIT MODEL OUTPUTS
# ============================================================

rope_health = safe_float(
    rope_prediction["health_percent"]
)

pulley_health = safe_float(
    pulley_prediction["health_percent"]
)


fleet_health = (
    rope_health
    + pulley_health
) / 2.0


# ============================================================
# SELECTED CONFIGURATION SUMMARY
# ============================================================

st.subheader("Selected Configuration")

config1, config2 = st.columns(2)


with config1:

    st.markdown("**🪢 Rope**")

    st.write(f"Number of ropes: {rope_num}")

    st.write(f"Rope diameter: {rope_diameter} mm")

    st.write(f"Rope age: {rope_age:.1f} years")


with config2:

    st.markdown("**⚙️ Pulley**")

    st.write(f"Pulley material: {pulley_material}")

    st.write(f"Pulley age: {pulley_age:.1f} years")


# ============================================================
# SECTION 3
# FLEET HEALTH & LIVE TELEMETRY
# ============================================================

st.header(
    "3. Fleet Health & Live Telemetry"
)


# ============================================================
# MAIN KPI ROW
# ============================================================

kpi1, kpi2, kpi3, kpi4 = st.columns(4)


with kpi1:

    st.metric(
        "Fleet Health Index",
        f"{fleet_health:.1f}%",
    )


with kpi2:

    st.metric(
        "Live Load",
        f"{load_kg:.0f} kg",
    )


with kpi3:

    st.metric(
        "Travel Speed",
        f"{speed_mps:.2f} m/s",
    )


with kpi4:

    st.metric(
        "Simulation Day",
        str(current_day),
    )


# ============================================================
# LIVE TELEMETRY
# ============================================================

st.subheader("Live Telemetry")


telemetry1, telemetry2, telemetry3, telemetry4 = (
    st.columns(4)
)


with telemetry1:

    st.metric(
        "Load",
        f"{load_kg:.0f} kg",
    )


with telemetry2:

    st.metric(
        "Speed",
        f"{speed_mps:.2f} m/s",
    )


with telemetry3:

    st.metric(
        "Trips / Day",
        f"{trips_per_day:.0f}",
    )


with telemetry4:

    st.metric(
        "Operating Hours",
        f"{operating_hours:.1f} h",
    )


st.success("● DATA STREAM / LIVE")


# ============================================================
# SECTION 4
# COMPONENT HEALTH & RUL
# ============================================================

st.header(
    "4. Component Health & RUL"
)


# ============================================================
# COMPONENT DISPLAY
# ============================================================

def show_component(
    prediction,
    age_years,
    icon,
):

    component = prediction["component"]

    health = safe_float(
        prediction["health_percent"]
    )

    physics_years = safe_float(
        prediction["physics_rul_years"]
    )

    ai_years = safe_float(
        prediction["ai_correction_years"]
    )

    hybrid_years = safe_float(
        prediction["hybrid_rul_years"]
    )

    physics_days = years_to_days(
        physics_years
    )

    hybrid_days = years_to_days(
        hybrid_years
    )

    risk = get_risk(
        health
    )

    st.subheader(
        f"{icon} {component} "
        f"{risk_icon(risk)} {risk}"
    )

    st.metric(
        "Health",
        f"{health:.1f}%",
    )

    st.write(
        f"**Age:** "
        f"{age_years:.1f} years"
    )

    st.write(
        f"**Physics RUL:** "
        f"{physics_days:,} days"
    )

    st.write(
        f"**AI correction:** "
        f"{signed_days(ai_years)}"
    )

    st.write(
        f"**Hybrid / Final RUL:** "
        f"{hybrid_days:,} days"
    )


component1, component2 = st.columns(2)


with component1:

    show_component(
        rope_prediction,
        rope_age,
        "🪢",
    )


with component2:

    show_component(
        pulley_prediction,
        pulley_age,
        "⚙️",
    )


# ============================================================
# SECTION 5
# FAST RELIABILITY CURVES
# ============================================================

st.header(
    "5. Reliability & RUL Analysis"
)


# ============================================================
# CACHED CURVE CALCULATION
# ============================================================

@st.cache_data(
    show_spinner=False
)
def calculate_curve(
    component_name,
    max_life,
    load_kg,
    speed_mps,
    trips_per_day,
    operating_hours,
    rope_num,
    rope_diameter,
    pulley_material,
):
    """
    Fast reliability calculation.

    Only 11 points are used.

    Results are cached by Streamlit, so the model
    does not repeatedly recalculate an unchanged curve.
    """

    ages = [
        round(
            max_life * i / 10,
            2,
        )
        for i in range(11)
    ]

    health = []

    for age in ages:

        # ----------------------------------------------------
        # ROPE
        # ----------------------------------------------------

        if component_name == "Rope":

            result = predict_rope(
                load_kg=load_kg,
                speed_mps=speed_mps,
                trips_per_day=trips_per_day,
                operating_hours_per_day=operating_hours,
                age_years=age,
                num_ropes=rope_num,
                rope_diameter_mm=rope_diameter,
            )

        # ----------------------------------------------------
        # PULLEY
        # ----------------------------------------------------

        elif component_name == "Pulley":

            result = predict_pulley(
                load_kg=load_kg,
                speed_mps=speed_mps,
                trips_per_day=trips_per_day,
                operating_hours_per_day=operating_hours,
                age_years=age,
                pulley_material=pulley_material,
            )

        health_value = safe_float(
            result["health_percent"]
        )

        health_value = max(
            0.0,
            min(
                100.0,
                health_value,
            ),
        )

        health.append(
            health_value
        )

    return ages, health


# ============================================================
# GRAPH CREATOR
# ============================================================

def create_reliability_graph(
    component_name,
    max_life,
    selected_age,
    current_health,
):

    ages, health = calculate_curve(
        component_name=component_name,
        max_life=max_life,
        load_kg=load_kg,
        speed_mps=speed_mps,
        trips_per_day=trips_per_day,
        operating_hours=operating_hours,
        rope_num=rope_num,
        rope_diameter=rope_diameter,
        pulley_material=pulley_material,
    )

    fig = go.Figure()


    # --------------------------------------------------------
    # HEALTH CURVE
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=ages,
            y=health,
            mode="lines+markers",
            name="Health",
            line=dict(
                width=2,
            ),
            marker=dict(
                size=4,
            ),
            hovertemplate=(
                "Age: %{x:.1f} years"
                "<br>"
                "Health: %{y:.1f}%"
                "<extra></extra>"
            ),
        )
    )


    # --------------------------------------------------------
    # CURRENT AGE
    # --------------------------------------------------------

    fig.add_trace(
        go.Scatter(
            x=[selected_age],
            y=[current_health],
            mode="markers",
            name="Selected",
            marker=dict(
                size=9,
            ),
            hovertemplate=(
                f"Selected age: "
                f"{selected_age:.1f} years"
                "<br>"
                f"Health: "
                f"{current_health:.1f}%"
                "<extra></extra>"
            ),
        )
    )


    # --------------------------------------------------------
    # 80% REFERENCE
    # --------------------------------------------------------

    fig.add_hline(
        y=80,
        line_dash="dot",
        line_width=1,
        annotation_text="80%",
        annotation_position="top left",
    )


    # --------------------------------------------------------
    # LAYOUT
    # --------------------------------------------------------

    fig.update_layout(
        title=dict(
            text=component_name,
            font=dict(
                size=15,
            ),
        ),

        xaxis=dict(
            title="Age (years)",
            showgrid=False,
        ),

        yaxis=dict(
            title="Health (%)",
            range=[0, 105],
            showgrid=True,
        ),

        height=280,

        margin=dict(
            l=45,
            r=15,
            t=45,
            b=40,
        ),

        showlegend=False,

        hovermode="closest",

        template="plotly_dark",

        font=dict(
            size=11,
        ),
    )

    return fig


# ============================================================
# ROPE + PULLEY RELIABILITY GRAPHS
# ============================================================

curve1, curve2 = st.columns(2)


with curve1:

    fig = create_reliability_graph(
        component_name="Rope",
        max_life=ROPE_MAX_LIFE_YEARS,
        selected_age=rope_age,
        current_health=rope_health,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


with curve2:

    fig = create_reliability_graph(
        component_name="Pulley",
        max_life=PULLEY_MAX_LIFE_YEARS,
        selected_age=pulley_age,
        current_health=pulley_health,
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={
            "displayModeBar": False,
            "responsive": True,
        },
    )


# ============================================================
# SIMULATION
# ============================================================

if st.session_state.running:

    if st.session_state.day_index < MAX_DAY:

        time.sleep(
            STEP_SECONDS
        )

        st.session_state.day_index += 1

        st.rerun()

    else:

        st.session_state.running = False

        st.success(
            "Simulation completed."
        )
