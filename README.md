# KONE ELEVATE – AI-Based Elevator Predictive Maintenance

## Project Overview
KONE ELEVATE is an intelligent predictive maintenance project designed to estimate the Remaining Useful Life (RUL) and health condition of critical elevator components using a hybrid approach that combines physics-based degradation models and Artificial Intelligence.

The system focuses on three major elevator components:
- **Wire Rope:** Uses fatigue analysis and cumulative damage estimation.
- **Pulley:** Uses a wear-based degradation model to estimate remaining useful life.
- **Elevator Door:** Uses a cycle-based degradation model to predict component life.

## Key Features
- Physics-based Remaining Useful Life prediction.
- Machine Learning-based AI correction using Random Forest and XGBoost models.
- Hybrid Physics + AI prediction approach.
- Component-wise health estimation.
- Synthetic elevator dataset generation and analysis.
- Data visualization for degradation and RUL comparison.

## Technologies Used
- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Random Forest Regression
- Matplotlib
- Streamlit configuration

## Project Objective
The main objective is to improve elevator maintenance planning by estimating component degradation and predicting potential maintenance requirements before component failure.

## Disclaimer
This project uses prototype physics-based models and generated datasets for demonstration and research purposes. It is not a certified engineering tool or an officially validated KONE maintenance system.
