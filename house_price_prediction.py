"""
=============================================================
  OptimusAutomate Internship – Task 2
  House Price Prediction
  Author : Aruba (Reg# 23-CS-4, UET Taxila)
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

# ── Dark theme ────────────────────────────────────────────────────────────────
DARK   = "#0f1117"
PANEL  = "#1a1d27"
ACCENT = "#7c6af7"          # purple
GREEN  = "#43e97b"
ORANGE = "#f7971e"
PINK   = "#f64f59"
CYAN   = "#00d2ff"
GOLD   = "#ffd700"
TEXT   = "#e0e0e0"
MUTED  = "#888888"

plt.rcParams.update({
    "figure.facecolor":  DARK,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    MUTED,
    "axes.labelcolor":   TEXT,
    "xtick.color":       MUTED,
    "ytick.color":       MUTED,
    "text.color":        TEXT,
    "grid.color":        "#2a2d3a",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "DejaVu Sans",
    "legend.facecolor":  PANEL,
    "legend.edgecolor":  MUTED,
})

# ── 1. Synthetic Dataset ───────────────────────────────────────────────────────
np.random.seed(42)
N = 500

locations    = ["Downtown", "Suburb", "Rural", "Uptown", "Midtown"]
loc_effect   = {"Downtown": 80000, "Uptown": 60000, "Midtown": 30000,
                "Suburb": 10000,  "Rural": -20000}

area          = np.random.randint(600, 4500, N)
bedrooms      = np.random.randint(1, 7, N)
bathrooms     = np.random.randint(1, 5, N)
age           = np.random.randint(0, 50, N)
garage        = np.random.randint(0, 4, N)
location_raw  = np.random.choice(locations, N)
dist_center   = np.random.uniform(1, 30, N)
crime_rate    = np.random.uniform(0.5, 10, N)
school_rating = np.random.uniform(1, 10, N)

base_price = (
    area * 120
    + bedrooms * 15000
    + bathrooms * 12000
    - age * 1500
    + garage * 8000
    + np.array([loc_effect[l] for l in location_raw])
    - dist_center * 3000
    - crime_rate * 5000
    + school_rating * 8000
    + np.random.normal(0, 20000, N)
)
price = np.clip(base_price, 50000, 1500000)

# Inject missing values (~5%)
df = pd.DataFrame({
    "Area_sqft":      area.astype(float),
    "Bedrooms":       bedrooms.astype(float),
    "Bathrooms":      bathrooms.astype(float),
    "Age_years":      age.astype(float),
    "Garage_spaces":  garage.astype(float),
    "Location":       location_raw,
    "Dist_Center_km": dist_center,
    "Crime_Rate":     crime_rate,
    "School_Rating":  school_rating,
    "Price":          price,
})

for col in ["Area_sqft", "Bedrooms", "Age_years", "School_Rating"]:
    mask = np.random.rand(N) < 0.05
    df.loc[mask, col] = np.nan

df.to_csv("/home/claude/house_data.csv", index=False)
print(f"✔ Dataset created  →  {df.shape[0]} rows × {df.shape[1]} cols")
print(df.head(3).to_string())

# ── 2. Pre-processing ──────────────────────────────────────────────────────────
print("\n── Missing values before imputation ──")
print(df.isnull().sum()[df.isnull().sum() > 0])

# Encode categorical first (before numeric detection)
le = LabelEncoder()
df["Location_enc"] = le.fit_transform(df["Location"])
df = df.drop("Location", axis=1)

num_cols = [c for c in df.select_dtypes(include=np.number).columns if c != "Price"]

# Fill missing with median (CoW-safe assignment)
medians = {col: df[col].median() for col in num_cols}
df = df.fillna(medians)

# Outlier clipping (IQR)
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    df[col] = df[col].clip(Q1 - 1.5*IQR, Q3 + 1.5*IQR)

# Absolute safety net
df = df.fillna(df.median(numeric_only=True))

print("\n✔ Pre-processing done. No missing values:", df.isnull().sum().sum())

# ── 3. Feature Selection ───────────────────────────────────────────────────────
feature_cols = [c for c in df.columns if c != "Price"]
X = df[feature_cols]
y = df["Price"]

corr = X.corrwith(y).abs().sort_values(ascending=False)
print("\n── Feature correlation with Price ──")
print(corr)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler  = StandardScaler()
Xs_train = scaler.fit_transform(X_train)
Xs_test  = scaler.transform(X_test)

# ── 4. Train Models ────────────────────────────────────────────────────────────
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression":  Ridge(alpha=10),
    "Lasso Regression":  Lasso(alpha=100),
    "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
}
if HAS_XGB:
    models["XGBoost"] = XGBRegressor(n_estimators=150, learning_rate=0.1,
                                     random_state=42, verbosity=0)

results = {}
for name, mdl in models.items():
    use_scaled = name in ("Linear Regression", "Ridge Regression", "Lasso Regression")
    Xtr = Xs_train if use_scaled else X_train
    Xte = Xs_test  if use_scaled else X_test

    mdl.fit(Xtr, y_train)
    preds = mdl.predict(Xte)

    mae  = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2   = r2_score(y_test, preds)
    cv   = cross_val_score(mdl, Xtr, y_train, cv=5, scoring="r2").mean()

    results[name] = {"MAE": mae, "RMSE": rmse, "R2": r2, "CV_R2": cv, "preds": preds}
    print(f"  {name:25s}  MAE={mae:,.0f}  RMSE={rmse:,.0f}  R²={r2:.4f}  CV-R²={cv:.4f}")

results_df = pd.DataFrame({k: {m: v for m, v in v.items() if m != "preds"}
                            for k, v in results.items()}).T
print("\n── Model Comparison ──")
print(results_df.to_string())

# ── 5. Feature Importance (Random Forest) ─────────────────────────────────────
rf_model   = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\n── Feature Importances (RF) ──")
print(importances)

# ══════════════════════════════════════════════════════════════════════════════
#  VISUALIZATIONS
# ══════════════════════════════════════════════════════════════════════════════
MODEL_COLORS = {
    "Linear Regression": ACCENT,
    "Ridge Regression":  CYAN,
    "Lasso Regression":  ORANGE,
    "Random Forest":     GREEN,
    "XGBoost":           PINK,
}
palette = [MODEL_COLORS.get(n, GOLD) for n in results.keys()]

# ─── Fig 1 : EDA Overview ───────────────────────────────────────────────────
fig1 = plt.figure(figsize=(18, 12), facecolor=DARK)
fig1.suptitle("House Price Prediction — EDA Overview",
              fontsize=20, fontweight="bold", color=TEXT, y=0.97)

gs = gridspec.GridSpec(2, 3, figure=fig1, hspace=0.45, wspace=0.35)

# Price distribution
ax = fig1.add_subplot(gs[0, 0])
ax.hist(df["Price"]/1e3, bins=35, color=ACCENT, edgecolor=DARK, alpha=0.85)
ax.set_title("Price Distribution", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Price ($K)", color=TEXT)
ax.set_ylabel("Count", color=TEXT)
ax.axvline(df["Price"].median()/1e3, color=GOLD, linewidth=2, linestyle="--", label=f'Median ${df["Price"].median()/1e3:.0f}K')
ax.legend(fontsize=9)
ax.grid(True)

# Area vs Price scatter
ax = fig1.add_subplot(gs[0, 1])
sc = ax.scatter(df["Area_sqft"], df["Price"]/1e3, c=df["Price"]/1e3,
                cmap="plasma", alpha=0.6, s=18, edgecolors="none")
plt.colorbar(sc, ax=ax, label="Price ($K)")
ax.set_title("Area vs Price", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Area (sqft)", color=TEXT)
ax.set_ylabel("Price ($K)", color=TEXT)
ax.grid(True)

# Bedrooms box plot
ax = fig1.add_subplot(gs[0, 2])
bed_groups = [df[df["Bedrooms"] == b]["Price"].values/1e3
              for b in sorted(df["Bedrooms"].unique())]
bp = ax.boxplot(bed_groups, patch_artist=True, medianprops=dict(color=GOLD, linewidth=2))
colors_box = [ACCENT, CYAN, GREEN, ORANGE, PINK, GOLD]
for patch, c in zip(bp["boxes"], colors_box):
    patch.set_facecolor(c)
    patch.set_alpha(0.75)
ax.set_title("Bedrooms vs Price", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Bedrooms", color=TEXT)
ax.set_ylabel("Price ($K)", color=TEXT)
ax.set_xticklabels([str(int(b)) for b in sorted(df["Bedrooms"].unique())])
ax.grid(True)

# Correlation heatmap
ax = fig1.add_subplot(gs[1, 0:2])
corr_matrix = df[feature_cols + ["Price"]].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, ax=ax, cmap="coolwarm", annot=True,
            fmt=".2f", annot_kws={"size": 7}, linewidths=0.5,
            linecolor=DARK, cbar_kws={"shrink": 0.8})
ax.set_title("Correlation Heatmap", color=TEXT, fontsize=12, fontweight="bold")
ax.tick_params(labelsize=8)

# Location vs Price
ax = fig1.add_subplot(gs[1, 2])
loc_means = df.copy()
loc_means["Location"] = le.inverse_transform(df["Location_enc"].astype(int))
loc_avg = loc_means.groupby("Location")["Price"].mean().sort_values(ascending=False)/1e3
bars = ax.barh(loc_avg.index, loc_avg.values,
               color=[ACCENT, CYAN, GREEN, ORANGE, PINK][:len(loc_avg)], alpha=0.85)
ax.set_title("Avg Price by Location", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Avg Price ($K)", color=TEXT)
ax.grid(True, axis="x")
for bar, val in zip(bars, loc_avg.values):
    ax.text(val + 1, bar.get_y() + bar.get_height()/2,
            f"${val:.0f}K", va="center", fontsize=9, color=TEXT)

plt.savefig("/home/claude/fig1_eda.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("✔ Saved fig1_eda.png")

# ─── Fig 2 : Predictions vs Actual ──────────────────────────────────────────
n_models = len(results)
cols_f2  = 3
rows_f2  = (n_models + cols_f2 - 1) // cols_f2

fig2, axes = plt.subplots(rows_f2, cols_f2,
                          figsize=(18, 6*rows_f2), facecolor=DARK)
fig2.suptitle("Predicted vs Actual House Prices",
              fontsize=20, fontweight="bold", color=TEXT, y=1.01)
axes = axes.flatten()

for i, (name, res) in enumerate(results.items()):
    ax = axes[i]
    preds = res["preds"]
    mn, mx = min(y_test.min(), preds.min())/1e3, max(y_test.max(), preds.max())/1e3
    ax.scatter(y_test/1e3, preds/1e3, alpha=0.55, s=20,
               color=MODEL_COLORS.get(name, GOLD), edgecolors="none")
    ax.plot([mn, mx], [mn, mx], color=GOLD, linewidth=1.8, linestyle="--", label="Perfect fit")
    ax.set_title(name, color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xlabel("Actual ($K)", color=TEXT)
    ax.set_ylabel("Predicted ($K)", color=TEXT)
    ax.legend(fontsize=9)
    ax.text(0.05, 0.92, f"R² = {res['R2']:.4f}", transform=ax.transAxes,
            color=GREEN, fontsize=11, fontweight="bold")
    ax.grid(True)

for j in range(i+1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.savefig("/home/claude/fig2_pred_vs_actual.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("✔ Saved fig2_pred_vs_actual.png")

# ─── Fig 3 : Model Comparison ────────────────────────────────────────────────
fig3, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor=DARK)
fig3.suptitle("Model Performance Comparison",
              fontsize=20, fontweight="bold", color=TEXT)

metrics = ["MAE", "RMSE", "R2"]
y_labels = ["MAE ($)", "RMSE ($)", "R² Score"]
bar_colors = palette

for ax, metric, ylabel in zip(axes, metrics, y_labels):
    vals = [results[n][metric] for n in results]
    names_short = [n.replace(" Regression", "\nReg.").replace(" ", "\n") for n in results]
    bars = ax.bar(names_short, vals, color=bar_colors, alpha=0.85, edgecolor=DARK)
    ax.set_title(ylabel, color=TEXT, fontsize=13, fontweight="bold")
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(True, axis="y")
    for bar, val in zip(bars, vals):
        label = f"{val:.4f}" if metric == "R2" else f"${val:,.0f}"
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(vals)*0.01,
                label, ha="center", va="bottom", fontsize=8.5, color=TEXT, fontweight="bold")

plt.tight_layout()
plt.savefig("/home/claude/fig3_model_comparison.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("✔ Saved fig3_model_comparison.png")

# ─── Fig 4 : Feature Importance + Residuals ──────────────────────────────────
fig4, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK)
fig4.suptitle("Feature Importance & Residual Analysis (Random Forest)",
              fontsize=16, fontweight="bold", color=TEXT)

# Feature importance
ax = axes[0]
imp_sorted = importances.sort_values()
colors_imp = plt.cm.plasma(np.linspace(0.2, 0.9, len(imp_sorted)))
bars = ax.barh(imp_sorted.index, imp_sorted.values, color=colors_imp, alpha=0.9)
ax.set_title("Feature Importances (Random Forest)", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Importance Score", color=TEXT)
ax.grid(True, axis="x")
for bar, val in zip(bars, imp_sorted.values):
    ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9, color=TEXT)

# Residuals
ax = axes[1]
rf_preds  = results["Random Forest"]["preds"]
residuals = y_test.values - rf_preds
ax.scatter(rf_preds/1e3, residuals/1e3, alpha=0.55, s=18,
           color=GREEN, edgecolors="none")
ax.axhline(0, color=GOLD, linewidth=2, linestyle="--")
ax.set_title("Residual Plot (Random Forest)", color=TEXT, fontsize=12, fontweight="bold")
ax.set_xlabel("Predicted Price ($K)", color=TEXT)
ax.set_ylabel("Residual ($K)", color=TEXT)
ax.grid(True)

plt.tight_layout()
plt.savefig("/home/claude/fig4_feature_residual.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("✔ Saved fig4_feature_residual.png")

# ─── Fig 5 : CV R² Comparison ────────────────────────────────────────────────
fig5, ax = plt.subplots(figsize=(12, 5), facecolor=DARK)
fig5.suptitle("Cross-Validation R² Scores (5-Fold)",
              fontsize=16, fontweight="bold", color=TEXT)

cv_vals  = [results[n]["CV_R2"] for n in results]
names_cv = list(results.keys())
bars = ax.bar(names_cv, cv_vals, color=palette, alpha=0.85, edgecolor=DARK, width=0.5)
ax.set_ylabel("CV R² Score", color=TEXT)
ax.set_ylim(0, 1.05)
ax.grid(True, axis="y")
for bar, val in zip(bars, cv_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
            f"{val:.4f}", ha="center", va="bottom", fontsize=11,
            color=TEXT, fontweight="bold")

plt.tight_layout()
plt.savefig("/home/claude/fig5_cv_scores.png", dpi=150, bbox_inches="tight", facecolor=DARK)
plt.close()
print("✔ Saved fig5_cv_scores.png")

print("\n✅ All done! Figures saved to /home/claude/")
