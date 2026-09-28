import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ---------------------------------------------------------
# 1. Load Experimental Dataset
# ---------------------------------------------------------
raw_data = """
293.15 | 0.00000 | 0.9982 | 1483.42
293.15 | 0.04995 | 1.0026 | 1488.82
293.15 | 0.09993 | 1.0071 | 1494.78
293.15 | 0.15421 | 1.0118 | 1499.21
293.15 | 0.20534 | 1.0163 | 1504.24
293.15 | 0.25121 | 1.0207 | 1510.66
293.15 | 0.29915 | 1.0254 | 1516.17
293.15 | 0.35042 | 1.0302 | 1521.11
293.15 | 0.40363 | 1.0348 | 1527.51
293.15 | 0.44926 | 1.0395 | 1532.31
293.15 | 0.49972 | 1.0436 | 1537.78
298.15 | 0.00000 | 0.9971 | 1498.62
298.15 | 0.04995 | 1.0011 | 1502.54
298.15 | 0.09993 | 1.0057 | 1507.97
298.15 | 0.15421 | 1.0102 | 1512.92
298.15 | 0.20534 | 1.0149 | 1517.69
298.15 | 0.25121 | 1.0193 | 1522.29
298.15 | 0.29915 | 1.0238 | 1528.68
298.15 | 0.35042 | 1.0282 | 1533.59
298.15 | 0.40363 | 1.0320 | 1539.43
298.15 | 0.44926 | 1.0372 | 1544.23
298.15 | 0.49972 | 1.0417 | 1550.08
303.15 | 0.00000 | 0.9957 | 1510.21
303.15 | 0.04995 | 0.9997 | 1516.77
303.15 | 0.09993 | 1.0043 | 1521.73
303.15 | 0.15421 | 1.0087 | 1526.94
303.15 | 0.20534 | 1.0129 | 1530.98
303.15 | 0.25121 | 1.0173 | 1536.37
303.15 | 0.29915 | 1.0218 | 1542.69
303.15 | 0.35042 | 1.0250 | 1548.36
303.15 | 0.40363 | 1.0308 | 1553.60
303.15 | 0.44926 | 1.0348 | 1558.86
303.15 | 0.49972 | 1.0392 | 1563.87
308.15 | 0.00000 | 0.9940 | 1519.42
308.15 | 0.04995 | 0.9982 | 1524.55
308.15 | 0.09993 | 1.0024 | 1529.57
308.15 | 0.15421 | 1.0068 | 1534.62
308.15 | 0.20534 | 1.0112 | 1539.76
308.15 | 0.25121 | 1.0156 | 1544.51
308.15 | 0.29915 | 1.0195 | 1548.53
308.15 | 0.35042 | 1.0239 | 1553.89
308.15 | 0.40363 | 1.0285 | 1558.05
308.15 | 0.44926 | 1.0326 | 1564.64
308.15 | 0.49972 | 1.0368 | 1569.83
313.15 | 0.00000 | 0.9920 | 1529.38
313.15 | 0.04995 | 0.9960 | 1534.77
313.15 | 0.09993 | 1.0003 | 1539.65
313.15 | 0.15421 | 1.0044 | 1544.64
313.15 | 0.20534 | 1.0086 | 1550.57
313.15 | 0.25121 | 1.0129 | 1555.83
313.15 | 0.29915 | 1.0173 | 1560.56
313.15 | 0.35042 | 1.0216 | 1565.79
313.15 | 0.40363 | 1.0258 | 1569.79
313.15 | 0.44926 | 1.0302 | 1574.72
313.15 | 0.49972 | 1.0341 | 1579.74
"""

lines = [line.strip().split(" | ") for line in raw_data.strip().split("\n")]
df = pd.DataFrame(lines, columns=["Temperature", "Molality", "Density", "Sound_Velocity"]).astype(float)

X = df[["Temperature", "Molality"]]
y_density = df["Density"]
y_sound = df["Sound_Velocity"]

# ---------------------------------------------------------
# 2. Validation Scheme and Model Pipelines
# ---------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Multiple Linear": LinearRegression(),
    "Polynomial (Degree 2)": Pipeline([("poly", PolynomialFeatures(degree=2)), ("reg", LinearRegression())]),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42)
}

# ---------------------------------------------------------
# 3. Model Evaluation Function
# ---------------------------------------------------------
def evaluate_models(X, y, target_name):
    print(f"\n=================== Performance Metrics: {target_name} ===================")
    results = {}
    for name, model in models.items():
        y_pred = cross_val_predict(model, X, y, cv=cv)

        r2 = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        mae = mean_absolute_error(y, y_pred)

        results[name] = {"y_pred": y_pred, "R2": r2, "RMSE": rmse, "MAE": mae}
        print(f"{name:25s} | R²: {r2:.5f} | RMSE: {rmse:.6f} | MAE: {mae:.6f}")
    return results

results_density = evaluate_models(X, y_density, "Density (g/cm³)")
results_sound = evaluate_models(X, y_sound, "Sound Velocity (m/s)")

# ---------------------------------------------------------
# 4. Plotting Function (Parity Plots & Residuals)
# ---------------------------------------------------------
def plot_performance(y_actual, results, target_name, unit):
    best_model_name = "Polynomial (Degree 2)"
    res = results[best_model_name]
    y_pred = res["y_pred"]
    residuals = y_actual - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Plot 1: Experimental vs Predicted (1:1 Line)
    axes[0].scatter(y_actual, y_pred, color='navy', alpha=0.7, edgecolors='k', label='CV Predictions')
    min_val, max_val = min(y_actual.min(), y_pred.min()), max(y_actual.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='1:1 Parity Line')
    axes[0].set_xlabel(f'Experimental {target_name} ({unit})', fontsize=11)
    axes[0].set_ylabel(f'Predicted {target_name} ({unit})', fontsize=11)
    axes[0].set_title(f'Experimental vs Predicted ({target_name})\nModel: {best_model_name}', fontsize=12)
    axes[0].legend()
    axes[0].grid(True, linestyle=':', alpha=0.6)

    textstr = f"$R^2$: {res['R2']:.5f}\nRMSE: {res['RMSE']:.5f}\nMAE: {res['MAE']:.5f}"
    axes[0].text(0.05, 0.82, textstr, transform=axes[0].transAxes, fontsize=10,
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Plot 2: Residual Distribution
    axes[1].hist(residuals, bins=12, color='crimson', edgecolor='black', alpha=0.7)
    axes[1].axvline(0, color='black', linestyle='--', linewidth=1.5)
    axes[1].set_xlabel(f'Residuals [Exp - Pred] ({unit})', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title(f'Residual Distribution ({target_name})', fontsize=12)
    axes[1].grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.show()

# Generate plots
plot_performance(y_density, results_density, "Density", "g/cm³")
plot_performance(y_sound, results_sound, "Sound Velocity", "m/s")

# ---------------------------------------------------------
# 5. Fit Final Production Models (Full Dataset)
# ---------------------------------------------------------
final_density_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2)),
    ("reg", LinearRegression())
])
final_density_model.fit(X, y_density)

final_sound_model = Pipeline([
    ("poly", PolynomialFeatures(degree=2)),
    ("reg", LinearRegression())
])
final_sound_model.fit(X, y_sound)

# ---------------------------------------------------------
# 6. User Prediction Function with Validation
# ---------------------------------------------------------
def predict_properties(temperature_k, molality_mol_kg):
    T_min, T_max = 293.15, 313.15
    m_min, m_max = 0.0, 0.50

    # Boundary warning for non-physical polynomial extrapolation
    if not (T_min <= temperature_k <= T_max) or not (m_min <= molality_mol_kg <= m_max):
        print(f"\n⚠️ WARNING: Input (T={temperature_k} K, m={molality_mol_kg}) is outside experimental bounds!")
        print(f"Valid domain: Temperature [{T_min}, {T_max}] K, Molality [{m_min}, {m_max}] mol/kg.")
        print("Polynomial predictions outside this range may yield non-physical results.\n")

    input_data = pd.DataFrame([[temperature_k, molality_mol_kg]], columns=["Temperature", "Molality"])

    pred_density = final_density_model.predict(input_data)[0]
    pred_sound = final_sound_model.predict(input_data)[0]

    return pred_density, pred_sound

# ---------------------------------------------------------
# 7. Dynamic User Input
# ---------------------------------------------------------
print("\n--- Enter Custom Experimental Conditions ---")
try:
    user_temp = float(input("Enter Temperature in Kelvin (e.g., 298.15): "))
    user_mol = float(input("Enter Molality in mol/kg (e.g., 0.20534): "))

    pred_d, pred_u = predict_properties(user_temp, user_mol)

    print(f"\n--- Prediction Results ---")
    print(f"Temperature             : {user_temp:.2f} K")
    print(f"Molality                : {user_mol:.5f} mol/kg")
    print(f"--------------------------")
    print(f"Predicted Density       : {pred_d:.4f} g/cm³")
    print(f"Predicted Sound Velocity: {pred_u:.2f} m/s")

except ValueError:
    print("Invalid input! Please enter numerical values.")