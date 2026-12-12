import pandas as pd
import matplotlib.pyplot as plt


# Load data
data = pd.read_csv("data/elevator_data.csv")


# -----------------------------
# GRAPH 1: FATIGUE DEGRADATION
# -----------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    data["day"],
    data["fatigue_damage"]
)

plt.xlabel("Operating Day")
plt.ylabel("Fatigue Damage")

plt.title("Wire Rope Fatigue Degradation")

plt.grid(True)

plt.show()


# -----------------------------
# GRAPH 2: PHYSICS RUL
# -----------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    data["day"],
    data["physics_rul_days"]
)

plt.xlabel("Operating Day")
plt.ylabel("RUL (Days)")

plt.title("Physics-Based Remaining Useful Life")

plt.grid(True)

plt.show()


# -----------------------------
# GRAPH 3: ACTUAL VS PHYSICS RUL
# -----------------------------

plt.figure(figsize=(10, 5))

plt.plot(
    data["day"],
    data["physics_rul_days"],
    label="Physics RUL"
)

plt.plot(
    data["day"],
    data["actual_rul_days"],
    label="Simulated Actual RUL"
)

plt.xlabel("Operating Day")
plt.ylabel("RUL (Days)")

plt.title("Physics RUL vs Simulated Actual RUL")

plt.legend()

plt.grid(True)

plt.show()