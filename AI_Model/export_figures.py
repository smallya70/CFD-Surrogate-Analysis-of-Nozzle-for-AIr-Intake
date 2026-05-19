"""
export_figures.py
-----------------
Generates key publication-ready PNG figures from CFD surrogate results
and saves them to Results/figures/.

Usage:
    python AI_Model/export_figures.py

Figures produced
----------------
01_r2_comparison.png            – R² bar chart for both surrogates
02_outlet_scatter.png           – CFD vs predicted scatter (4 outlet variables)
03_outlet_pct_error.png         – % error distribution for outlet surrogate
04_design_space.png             – Design-space scatter plot of 50 cases
05_centerline_profiles.png      – Sample CFD centerline profiles (U / p / T)
06_centerline_scatter.png       – CFD vs predicted scatter (centerline UPT)
07_centerline_pct_error.png     – % error histogram (centerline UPT)
08_unseen_comparison.png        – CFD vs surrogate on unseen case (centerline)
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")           # no display needed
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
OUT  = ROOT / "Results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

OUTLET_METRICS   = ROOT / "AI_Model" / "metrics_38_good.json"
CENTERLINE_METRICS = ROOT / "AI_Model" / "centerline_UPT_metrics_multitime.json"
OUTLET_VERIFY    = ROOT / "Results" / "surrogate_verification_38_good.csv"
CENTERLINE_DATA  = ROOT / "Results" / "centerline_fields_38_good_multitime.csv"
UNSEEN_COMP      = ROOT / "Results" / "centerline_unseen_001_UPT_comparison.csv"
DESIGN_50        = ROOT / "Results" / "design_points_50.csv"

# ── Shared style ──────────────────────────────────────────────────────────────
BLUE   = "#1f6feb"
ORANGE = "#f97316"
GREEN  = "#22c55e"
RED    = "#ef4444"
GREY   = "#94a3b8"

plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.size":         11,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.grid":         True,
    "grid.alpha":        0.35,
    "figure.dpi":        150,
})

def savefig(name: str):
    path = OUT / name
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    print(f"  saved → {path.relative_to(ROOT)}")


# ── Figure 1 – R² comparison bar chart ───────────────────────────────────────
def fig_r2_comparison():
    om = json.loads(OUTLET_METRICS.read_text())
    cm = json.loads(CENTERLINE_METRICS.read_text())

    # Best model for each surrogate
    om_best = next(m for m in om["model_comparison"] if m["name"] == om["selected_model"])
    cm_best = next(m for m in cm["model_comparison"] if m["name"] == cm["selected_model"])

    outlet_labels  = ["Outlet U", "Outlet T", "Outlet p", "Outlet ρ"]
    outlet_r2      = [
        om_best["r2"]["outlet_U_mag_m_s"],
        om_best["r2"]["outlet_T_K"],
        om_best["r2"]["outlet_p_Pa"],
        om_best["r2"]["outlet_rho_kg_m3"],
    ]
    cl_labels = ["Centerline U", "Centerline p", "Centerline T"]
    cl_r2     = [
        cm_best["r2"]["U_mag_m_s"],
        cm_best["r2"]["p_Pa"],
        cm_best["r2"]["T_K"],
    ]

    all_labels = outlet_labels + cl_labels
    all_r2     = outlet_r2 + cl_r2
    colors     = [BLUE] * 4 + [ORANGE] * 3

    fig, ax = plt.subplots(figsize=(9, 4.5))
    bars = ax.barh(all_labels[::-1], all_r2[::-1], color=colors[::-1], height=0.55)
    for bar, val in zip(bars, all_r2[::-1]):
        ax.text(val - 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", ha="right", fontsize=9, color="white", fontweight="bold")
    ax.set_xlim(0.99, 1.0005)
    ax.set_xlabel("R² score")
    ax.set_title("Surrogate Model Accuracy — R² Score (cross-validation)", fontweight="bold")

    from matplotlib.patches import Patch
    legend_handles = [Patch(color=BLUE, label="Outlet scalar surrogate (GP)"),
                      Patch(color=ORANGE, label="Centerline UPT surrogate (MLP, time-dependent)")]
    ax.legend(handles=legend_handles, loc="lower right")
    savefig("01_r2_comparison.png")


# ── Figure 2 – Outlet CFD vs predicted scatter ────────────────────────────────
def fig_outlet_scatter():
    df = pd.read_csv(OUTLET_VERIFY)

    pairs = [
        ("actual_outlet_U_mag_m_s", "predicted_outlet_U_mag_m_s", "Velocity U (m/s)", BLUE),
        ("actual_outlet_T_K",       "predicted_outlet_T_K",       "Temperature T (K)", ORANGE),
        ("actual_outlet_p_Pa",      "predicted_outlet_p_Pa",      "Pressure p (Pa)",   GREEN),
        ("actual_outlet_rho_kg_m3", "predicted_outlet_rho_kg_m3", "Density ρ (kg/m³)", RED),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))
    for ax, (col_act, col_pred, label, color) in zip(axes.flat, pairs):
        x, y = df[col_act], df[col_pred]
        ax.scatter(x, y, color=color, alpha=0.75, s=40, edgecolors="none")
        lims = [min(x.min(), y.min()) * 0.99, max(x.max(), y.max()) * 1.01]
        ax.plot(lims, lims, "k--", lw=1, label="Perfect fit")
        r2 = 1 - ((y - x) ** 2).sum() / ((x - x.mean()) ** 2).sum()
        ax.set_xlabel(f"CFD  —  {label}")
        ax.set_ylabel(f"Surrogate  —  {label}")
        ax.set_title(f"{label}   R² = {r2:.6f}", fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Outlet Scalar Surrogate: CFD vs Predicted", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    savefig("02_outlet_scatter.png")


# ── Figure 3 – Outlet % error distribution ────────────────────────────────────
def fig_outlet_pct_error():
    df = pd.read_csv(OUTLET_VERIFY)

    cols   = ["pct_error_outlet_U_mag_m_s", "pct_error_outlet_T_K",
              "pct_error_outlet_p_Pa",       "pct_error_outlet_rho_kg_m3"]
    labels = ["U (m/s)", "T (K)", "p (Pa)", "ρ (kg/m³)"]
    colors = [BLUE, ORANGE, GREEN, RED]

    fig, axes = plt.subplots(1, 4, figsize=(14, 4), sharey=False)
    for ax, col, label, color in zip(axes, cols, labels, colors):
        data = df[col].abs()
        ax.hist(data, bins=10, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(data.mean(), color="black", lw=1.5, linestyle="--", label=f"mean {data.mean():.4f}%")
        ax.set_xlabel(f"|% error|  {label}")
        ax.set_ylabel("Cases")
        ax.set_title(label, fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Outlet Surrogate: Absolute % Error Distribution", fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("03_outlet_pct_error.png")


# ── Figure 4 – Design space scatter ──────────────────────────────────────────
def fig_design_space():
    df = pd.read_csv(DESIGN_50)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sc0 = axes[0].scatter(df["mass_flow_kg_s"] * 1000, df["inlet_temperature_K"],
                          c=df["outlet_pressure_Pa"] / 1000, cmap="plasma", s=55, edgecolors="grey", lw=0.4)
    plt.colorbar(sc0, ax=axes[0], label="Outlet pressure (kPa)")
    axes[0].set_xlabel("Mass flow rate (g/s)")
    axes[0].set_ylabel("Inlet temperature (K)")
    axes[0].set_title("Design Space — 50 sampled cases", fontweight="bold")

    sc1 = axes[1].scatter(df["mass_flow_kg_s"] * 1000, df["outlet_pressure_Pa"] / 1000,
                          c=df["inlet_temperature_K"], cmap="coolwarm", s=55, edgecolors="grey", lw=0.4)
    plt.colorbar(sc1, ax=axes[1], label="Inlet temperature (K)")
    axes[1].set_xlabel("Mass flow rate (g/s)")
    axes[1].set_ylabel("Outlet pressure (kPa)")
    axes[1].set_title("Design Space — mass flow vs outlet pressure", fontweight="bold")

    fig.tight_layout()
    savefig("04_design_space.png")


# ── Figure 5 – Sample centerline profiles ────────────────────────────────────
def fig_centerline_profiles():
    df = pd.read_csv(CENTERLINE_DATA)

    # Pick the first case at time=300
    case  = df["case_id"].unique()[0]
    t300  = df[(df["case_id"] == case) & (df["result_time"] == 300.0)].sort_values("x_m")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    configs = [
        ("U_mag_m_s", "Velocity magnitude (m/s)", BLUE),
        ("p_Pa",      "Static pressure (Pa)",      ORANGE),
        ("T_K",       "Temperature (K)",            GREEN),
    ]
    for ax, (col, ylabel, color) in zip(axes, configs):
        ax.plot(t300["x_m"] * 1000, t300[col], color=color, lw=2)
        ax.set_xlabel("Axial position (mm)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{ylabel.split('(')[0].strip()}\n({case}, t = 300 s)", fontweight="bold")

    fig.suptitle("Sample CFD Centerline Profiles Along Nozzle Axis", fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("05_centerline_profiles.png")


# ── Figure 6 – Centerline surrogate: CFD vs predicted scatter ─────────────────
def fig_centerline_scatter():
    """Uses the trained surrogate to predict on the training data and scatter vs CFD."""
    import joblib

    model_path = ROOT / "AI_Model" / "centerline_UPT_surrogate_multitime.joblib"
    if not model_path.exists():
        print("  SKIP fig 6: multitime model not found")
        return

    df    = pd.read_csv(CENTERLINE_DATA)
    model = joblib.load(model_path)

    X = df[["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa", "result_time", "x_m"]].values
    preds = model.predict(X)           # shape (N, 3) → U, p, T

    targets = [("U_mag_m_s", "U (m/s)", BLUE),
               ("p_Pa",      "p (Pa)",   ORANGE),
               ("T_K",       "T (K)",    GREEN)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    for i, (ax, (col, label, color)) in enumerate(zip(axes, targets)):
        cfd  = df[col].values
        pred = preds[:, i]
        # subsample for readability (max 3000 points)
        idx  = np.random.default_rng(0).choice(len(cfd), min(3000, len(cfd)), replace=False)
        ax.scatter(cfd[idx], pred[idx], color=color, alpha=0.3, s=8, edgecolors="none")
        lims = [min(cfd.min(), pred.min()) * 0.99, max(cfd.max(), pred.max()) * 1.01]
        ax.plot(lims, lims, "k--", lw=1)
        r2 = 1 - ((pred - cfd) ** 2).sum() / ((cfd - cfd.mean()) ** 2).sum()
        ax.set_xlabel(f"CFD  —  {label}")
        ax.set_ylabel(f"Surrogate  —  {label}")
        ax.set_title(f"{label}   R² = {r2:.4f}", fontweight="bold")

    fig.suptitle("Centerline UPT Surrogate: CFD vs Predicted (all cases, all times)",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("06_centerline_scatter.png")


# ── Figure 7 – Centerline % error histograms ─────────────────────────────────
def fig_centerline_pct_error():
    import joblib

    model_path = ROOT / "AI_Model" / "centerline_UPT_surrogate_multitime.joblib"
    if not model_path.exists():
        print("  SKIP fig 7: multitime model not found")
        return

    df    = pd.read_csv(CENTERLINE_DATA)
    model = joblib.load(model_path)

    X     = df[["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa", "result_time", "x_m"]].values
    preds = model.predict(X)

    targets = [("U_mag_m_s", "U (m/s)", BLUE),
               ("p_Pa",      "p (Pa)",   ORANGE),
               ("T_K",       "T (K)",    GREEN)]

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, (ax, (col, label, color)) in enumerate(zip(axes, targets)):
        cfd  = df[col].values
        pred = preds[:, i]
        pct  = np.abs((pred - cfd) / (np.abs(cfd) + 1e-12)) * 100
        # cap at 20 % for readability
        pct  = np.clip(pct, 0, 20)
        ax.hist(pct, bins=30, color=color, alpha=0.85, edgecolor="white")
        ax.axvline(pct.mean(), color="black", lw=1.5, linestyle="--",
                   label=f"mean {pct.mean():.3f}%")
        ax.set_xlabel("|% error|")
        ax.set_ylabel("Samples")
        ax.set_title(f"{label}  (capped at 20 %)", fontweight="bold")
        ax.legend(fontsize=8)

    fig.suptitle("Centerline UPT Surrogate: Absolute % Error Distribution",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    savefig("07_centerline_pct_error.png")


# ── Figure 8 – Unseen case comparison ─────────────────────────────────────────
def fig_unseen_comparison():
    if not UNSEEN_COMP.exists():
        print("  SKIP fig 8: unseen comparison CSV not found")
        return

    df = pd.read_csv(UNSEEN_COMP).sort_values("x_m")
    x  = df["x_m"] * 1000   # mm

    targets = [
        ("cfd_U_mag_m_s", "surrogate_U_mag_m_s", "pct_error_U_mag_m_s", "Velocity U (m/s)", BLUE),
        ("cfd_p_Pa",      "surrogate_p_Pa",       "pct_error_p_Pa",       "Pressure p (Pa)",  ORANGE),
        ("cfd_T_K",       "surrogate_T_K",         "pct_error_T_K",         "Temperature T (K)", GREEN),
    ]

    fig = plt.figure(figsize=(16, 9))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    for col_idx, (col_cfd, col_sur, col_pct, label, color) in enumerate(targets):
        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_bot = fig.add_subplot(gs[1, col_idx])

        ax_top.plot(x, df[col_cfd], "k-",  lw=2,   label="CFD")
        ax_top.plot(x, df[col_sur], "--",  lw=1.8, color=color, label="Surrogate")
        ax_top.set_xlabel("Axial position (mm)")
        ax_top.set_ylabel(label)
        ax_top.set_title(label, fontweight="bold")
        ax_top.legend(fontsize=8)

        pct = df[col_pct].abs() if col_pct in df.columns else \
              ((df[col_sur] - df[col_cfd]).abs() / (df[col_cfd].abs() + 1e-12) * 100)
        ax_bot.fill_between(x, pct, alpha=0.5, color=color)
        ax_bot.plot(x, pct, color=color, lw=1.2)
        ax_bot.set_xlabel("Axial position (mm)")
        ax_bot.set_ylabel("|% error|")
        ax_bot.set_title(f"Error — {label}", fontweight="bold")

    fig.suptitle("Unseen Case Validation: CFD vs Centerline Surrogate", fontsize=14, fontweight="bold")
    savefig("08_unseen_comparison.png")


# ── Run all ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"Exporting figures to {OUT} ...\n")
    fig_r2_comparison()
    fig_outlet_scatter()
    fig_outlet_pct_error()
    fig_design_space()
    fig_centerline_profiles()
    fig_centerline_scatter()
    fig_centerline_pct_error()
    fig_unseen_comparison()
    print(f"\nDone — {len(list(OUT.glob('*.png')))} PNG files in Results/figures/")
