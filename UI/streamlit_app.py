#!/usr/bin/env python3
"""Streamlit test UI for the nozzle CFD surrogate."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "AI_Model" / "nozzle_surrogate_38_good.joblib"
CENTERLINE_MODEL_PATH = ROOT / "AI_Model" / "centerline_UPT_surrogate_multitime.joblib"
BOUNDS_PATH = ROOT / "AI_Model" / "input_bounds_38_good.json"
METRICS_PATH = ROOT / "AI_Model" / "metrics_38_good.json"
CENTERLINE_METRICS_PATH = ROOT / "AI_Model" / "centerline_UPT_metrics_multitime.json"
NOZZLE_STL_PATH = ROOT / "CAD" / "NozzleFluid.stl"
SAMPLED_CASE_ROOTS = [ROOT / "Results" / "cases_unseen", ROOT / "Results" / "cases_50"]

INPUT_COLUMNS = ["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa"]
OUTPUT_COLUMNS = ["outlet_U_mag_m_s", "outlet_T_K", "outlet_p_Pa", "outlet_rho_kg_m3"]

INPUT_LABELS = {
    "mass_flow_kg_s": "Mass flow",
    "inlet_temperature_K": "Inlet temperature",
    "outlet_pressure_Pa": "Outlet pressure",
}

INPUT_UNITS = {
    "mass_flow_kg_s": "kg/s",
    "inlet_temperature_K": "K",
    "outlet_pressure_Pa": "Pa",
}

OUTPUT_LABELS = {
    "outlet_U_mag_m_s": "Outlet velocity",
    "outlet_T_K": "Outlet temperature",
    "outlet_p_Pa": "Outlet pressure",
    "outlet_rho_kg_m3": "Outlet density",
}

OUTPUT_UNITS = {
    "outlet_U_mag_m_s": "m/s",
    "outlet_T_K": "K",
    "outlet_p_Pa": "Pa",
    "outlet_rho_kg_m3": "kg/m3",
}

VIEW_AXES = {
    "Side": (0, 1),
    "Top": (0, 2),
    "Isometric": None,
}

FIELD_OPTIONS = {
    "Velocity magnitude": ("Umag", "m/s"),
    "Pressure": ("p", "Pa"),
    "Temperature": ("T", "K"),
}


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_resource
def load_centerline_model(path: str = str(CENTERLINE_MODEL_PATH)):
    return joblib.load(path)


@st.cache_data
def load_bounds() -> dict[str, dict[str, float]]:
    return json.loads(BOUNDS_PATH.read_text())["bounds"]


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text())


@st.cache_data
def load_centerline_metrics(path: str = str(CENTERLINE_METRICS_PATH)) -> dict:
    return json.loads(Path(path).read_text())


@st.cache_data
def load_stl_triangles(path: Path) -> list[tuple[tuple[float, float, float], ...]]:
    data = path.read_bytes()
    if len(data) < 84:
        raise RuntimeError(f"STL file is too small: {path}")

    triangle_count = struct.unpack_from("<I", data, 80)[0]
    triangles = []
    offset = 84
    for _ in range(triangle_count):
        if offset + 50 > len(data):
            break
        values = struct.unpack_from("<12fH", data, offset)
        vertices = values[3:12]
        triangle = (
            (vertices[0], vertices[1], vertices[2]),
            (vertices[3], vertices[4], vertices[5]),
            (vertices[6], vertices[7], vertices[8]),
        )
        if all(math.isfinite(coordinate) for point in triangle for coordinate in point):
            triangles.append(triangle)
        offset += 50
    return triangles


def project_point(point: tuple[float, float, float], view: str) -> tuple[float, float]:
    x, y, z = point
    axes = VIEW_AXES[view]
    if axes is not None:
        values = (x, y, z)
        return values[axes[0]], values[axes[1]]

    iso_x = x - 0.65 * y
    iso_y = 0.34 * x + 0.72 * y - z
    return iso_x, iso_y


def nozzle_svg(triangles: list[tuple[tuple[float, float, float], ...]], view: str) -> str:
    projected_triangles = [[project_point(point, view) for point in triangle] for triangle in triangles]
    xs = [point[0] for triangle in projected_triangles for point in triangle]
    ys = [point[1] for triangle in projected_triangles for point in triangle]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    width = 920
    height = 360
    margin = 26
    scale_x = (width - 2 * margin) / (max_x - min_x or 1.0)
    scale_y = (height - 2 * margin) / (max_y - min_y or 1.0)
    factor = min(scale_x, scale_y)
    offset_x = (width - factor * (max_x - min_x)) / 2
    offset_y = (height - factor * (max_y - min_y)) / 2

    def to_screen(point: tuple[float, float]) -> tuple[float, float]:
        px = offset_x + (point[0] - min_x) * factor
        py = height - (offset_y + (point[1] - min_y) * factor)
        return px, py

    stride = max(len(projected_triangles) // 950, 1)
    paths = []
    for triangle in projected_triangles[::stride]:
        screen = [to_screen(point) for point in triangle]
        points = " ".join(f"{x:.2f},{y:.2f}" for x, y in screen)
        paths.append(f'<polygon points="{points}" />')

    return f"""
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Nozzle {view.lower()} view">
  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#f8fafc" />
  <g class="nozzle-mesh">
    {''.join(paths)}
  </g>
  <text x="24" y="34">{view} view - CAD/NozzleFluid.stl</text>
  <text x="24" y="{height - 18}">Length: 200 mm, max radius: 20 mm</text>
</svg>
"""


@st.cache_data
def nozzle_radius_profile(path: Path) -> list[tuple[float, float]]:
    triangles = load_stl_triangles(path)
    points = [point for triangle in triangles for point in triangle]
    radii_by_x = {}
    for x, y, z in points:
        key = round(x, 6)
        radii_by_x[key] = max(radii_by_x.get(key, 0.0), math.sqrt(y * y + z * z))
    return [(x / 1000.0, radius / 1000.0) for x, radius in sorted(radii_by_x.items())]


def sampled_cases() -> dict[str, Path]:
    cases = {}
    for root in SAMPLED_CASE_ROOTS:
        if not root.exists():
            continue
        for case_dir in sorted(root.glob("case*")):
            if (case_dir / "postProcessing" / "centerline").exists():
                cases[case_dir.name] = case_dir
    return cases


def sampled_times(case_dir: Path) -> list[str]:
    centerline = case_dir / "postProcessing" / "centerline"
    times = []
    for path in centerline.iterdir():
        if (path / "line.xy").exists():
            try:
                times.append((float(path.name), path.name))
            except ValueError:
                pass
    return [name for _, name in sorted(times)]


@st.cache_data
def load_centerline(path: Path) -> pd.DataFrame:
    data = pd.read_csv(
        path,
        comment="#",
        sep=r"\s+",
        names=["x", "U_x", "U_y", "U_z", "p", "T"],
        engine="python",
    )
    data["Umag"] = (data["U_x"] ** 2 + data["U_y"] ** 2 + data["U_z"] ** 2) ** 0.5
    return data


def lerp_color(start: tuple[int, int, int], end: tuple[int, int, int], fraction: float) -> str:
    fraction = min(max(fraction, 0.0), 1.0)
    rgb = [round(start[index] + (end[index] - start[index]) * fraction) for index in range(3)]
    return f"rgb({rgb[0]}, {rgb[1]}, {rgb[2]})"


def field_color(value: float, lower: float, upper: float) -> str:
    fraction = 0.5 if upper == lower else (value - lower) / (upper - lower)
    if fraction < 0.5:
        return lerp_color((35, 99, 196), (245, 204, 92), fraction * 2.0)
    return lerp_color((245, 204, 92), (198, 45, 45), (fraction - 0.5) * 2.0)


def radius_at(profile: list[tuple[float, float]], x: float) -> float:
    best_x, best_radius = min(profile, key=lambda item: abs(item[0] - x))
    return best_radius


def centerline_field_svg(data: pd.DataFrame, profile: list[tuple[float, float]], field: str, unit: str) -> str:
    if "x" not in data.columns and "x_m" in data.columns:
        data = data.rename(columns={"x_m": "x"})
    if "x" not in data.columns:
        data = data.rename(columns={data.columns[0]: "x"})

    width = 920
    height = 360
    margin_x = 36
    mid_y = 170
    scale_y = 5200
    min_x = min(x for x, _ in profile)
    max_x = max(x for x, _ in profile)
    x_scale = (width - 2 * margin_x) / (max_x - min_x)

    def sx(x: float) -> float:
        return margin_x + (x - min_x) * x_scale

    top_points = [(sx(x), mid_y - radius * scale_y) for x, radius in profile]
    bottom_points = [(sx(x), mid_y + radius * scale_y) for x, radius in reversed(profile)]
    outline = " ".join(f"{x:.2f},{y:.2f}" for x, y in [*top_points, *bottom_points])

    values = data[field].astype(float)
    lower = float(values.min())
    upper = float(values.max())
    bars = []
    rows = data.sort_values("x").reset_index(drop=True)
    for index in range(len(rows) - 1):
        x0 = float(rows.loc[index, "x"])
        x1 = float(rows.loc[index + 1, "x"])
        value = float(rows.loc[index, field])
        center_x = (x0 + x1) / 2.0
        radius = max(radius_at(profile, center_x), 0.001)
        band_height = max(radius * scale_y * 1.5, 8.0)
        bars.append(
            f'<rect x="{sx(x0):.2f}" y="{mid_y - band_height / 2:.2f}" '
            f'width="{max(sx(x1) - sx(x0), 1):.2f}" height="{band_height:.2f}" '
            f'fill="{field_color(value, lower, upper)}"><title>x={x0:.4f} m, {field}={value:.6g} {unit}</title></rect>'
        )

    ticks = []
    for fraction in [0.0, 0.25, 0.5, 0.75, 1.0]:
        value = lower + (upper - lower) * fraction
        x = margin_x + fraction * 240
        ticks.append(
            f'<rect x="{x:.1f}" y="306" width="48" height="14" fill="{field_color(value, lower, upper)}" />'
        )
        ticks.append(f'<text x="{x:.1f}" y="342">{value:.4g}</text>')

    return f"""
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Centerline field view">
  <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#f8fafc" />
  <polygon points="{outline}" fill="#ffffff" stroke="#334155" stroke-width="2" />
  <clipPath id="nozzleClip">
    <polygon points="{outline}" />
  </clipPath>
  <g clip-path="url(#nozzleClip)">
    {''.join(bars)}
  </g>
  <line x1="{sx(min_x):.2f}" y1="{mid_y}" x2="{sx(max_x):.2f}" y2="{mid_y}" stroke="#0f172a" stroke-width="1" stroke-dasharray="5 5" opacity="0.45" />
  <text x="24" y="34">{field} centerline distribution</text>
  <text x="24" y="288">Range: {lower:.6g} to {upper:.6g} {unit}</text>
  {''.join(ticks)}
</svg>
"""


def predict_centerline_distribution(values: dict[str, float], model, result_time: float) -> pd.DataFrame:
    x_values = [x for x, _ in radius_profile]
    frame = pd.DataFrame(
        {
            "mass_flow_kg_s": values["mass_flow_kg_s"],
            "inlet_temperature_K": values["inlet_temperature_K"],
            "outlet_pressure_Pa": values["outlet_pressure_Pa"],
            "result_time": result_time,
            "x_m": x_values,
        }
    )
    prediction = model.predict(frame[["mass_flow_kg_s", "inlet_temperature_K", "outlet_pressure_Pa", "result_time", "x_m"]])
    frame["x"] = frame["x_m"]
    frame["Umag"] = prediction[:, 0]
    frame["p"] = prediction[:, 1]
    frame["T"] = prediction[:, 2]
    return frame


def midpoint(bounds: dict[str, float]) -> float:
    return (bounds["min"] + bounds["max"]) / 2.0


def slider_step(column: str, bounds: dict[str, float]) -> float:
    span = bounds["max"] - bounds["min"]
    if column == "outlet_pressure_Pa":
        return 10.0
    if column == "inlet_temperature_K":
        return 0.1
    return max(span / 1000.0, 1e-6)


def format_value(value: float, unit: str) -> str:
    if unit == "Pa":
        return f"{value:,.2f} {unit}"
    if unit == "kg/s":
        return f"{value:.6f} {unit}"
    if unit == "kg/m3":
        return f"{value:.6f} {unit}"
    return f"{value:.4f} {unit}"


st.set_page_config(page_title="Nozzle CFD & Surrogate Field Viewer", layout="wide")

model = load_model()
centerline_model = load_centerline_model(str(CENTERLINE_MODEL_PATH))
bounds = load_bounds()
metrics = load_metrics()
centerline_metrics = load_centerline_metrics(str(CENTERLINE_METRICS_PATH))
triangles = load_stl_triangles(NOZZLE_STL_PATH)
radius_profile = nozzle_radius_profile(NOZZLE_STL_PATH)
cases_with_samples = sampled_cases()

with st.sidebar:
    st.header("Inputs")
    values = {}
    for column in INPUT_COLUMNS:
        limits = bounds[column]
        values[column] = st.slider(
            f"{INPUT_LABELS[column]} ({INPUT_UNITS[column]})",
            min_value=float(limits["min"]),
            max_value=float(limits["max"]),
            value=float(midpoint(limits)),
            step=float(slider_step(column, limits)),
        )
    st.header("Display")
    display_mode = st.radio("Mode", ["CFD centerline field", "Geometry mesh"])
    nozzle_view = None
    if display_mode == "Geometry mesh":
        nozzle_view = st.selectbox("Nozzle view", list(VIEW_AXES.keys()))
    st.header("CFD field")
    if display_mode == "CFD centerline field":
        field_source = st.radio("Field source", ["Surrogate U/p/T distribution", "Sampled CFD centerline"])
        if field_source == "Surrogate U/p/T distribution":
            surrogate_time = st.select_slider(
                "Simulation time step",
                options=[200, 250, 300],
                value=300,
            )
        else:
            surrogate_time = 300
        if field_source == "Sampled CFD centerline" and cases_with_samples:
            selected_case = st.selectbox("Sampled case", list(cases_with_samples.keys()))
            available_times = sampled_times(cases_with_samples[selected_case])
            selected_time = st.selectbox("Time frame", available_times, index=max(len(available_times) - 1, 0))
        else:
            selected_case = None
            selected_time = None
        field_labels = list(FIELD_OPTIONS.keys())
        selected_field_label = st.selectbox("Field", field_labels)
    else:
        field_source = None
        selected_case = None
        selected_time = None
        selected_field_label = None

if field_source == "Sampled CFD centerline":
    st.title("CFD Nozzle Viewer")
elif field_source == "Surrogate U/p/T distribution":
    st.title("Surrogate Viewer")
else:
    st.title("Nozzle CFD & Surrogate Field Viewer")

input_frame = pd.DataFrame([values], columns=INPUT_COLUMNS)
prediction = model.predict(input_frame)[0]
outputs = {column: float(prediction[index]) for index, column in enumerate(OUTPUT_COLUMNS)}

st.markdown(
    """
    <style>
      /* ── Global ── */
      html, body, [class*="css"] { font-family: "Inter", "Segoe UI", sans-serif; }

      /* ── Nozzle SVG ── */
      .nozzle-mesh polygon {
        fill: rgba(31, 111, 235, 0.10);
        stroke: rgba(15, 23, 42, 0.30);
        stroke-width: 0.55;
      }
      svg text { fill: #334155; font: 14px "Inter", sans-serif; }

      /* ── Metric cards ── */
      [data-testid="metric-container"] {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.07);
      }
      [data-testid="stMetricValue"] { color: #1e40af; font-weight: 700; }

      /* ── Section headers ── */
      h1 { color: #0f172a !important; font-weight: 800 !important; }
      h2, h3 { color: #1e3a5f !important; font-weight: 700 !important; }

      /* ── Sidebar – light blue-grey so all labels stay readable ── */
      [data-testid="stSidebar"] {
        background: #dbeafe !important;
      }
      [data-testid="stSidebar"] h1,
      [data-testid="stSidebar"] h2,
      [data-testid="stSidebar"] h3,
      [data-testid="stSidebar"] label,
      [data-testid="stSidebar"] p,
      [data-testid="stSidebar"] span,
      [data-testid="stSidebar"] div { color: #0f172a !important; }
      /* Slider value labels */
      [data-testid="stSidebar"] [data-testid="stTickBarMin"],
      [data-testid="stSidebar"] [data-testid="stTickBarMax"],
      [data-testid="stSidebar"] .stSlider span { color: #1e3a5f !important; font-weight: 600; }
      /* Radio & selectbox text */
      [data-testid="stSidebar"] .stRadio label,
      [data-testid="stSidebar"] .stSelectbox label { color: #0f172a !important; font-weight: 500; }
      /* Header text */
      [data-testid="stSidebar"] .stMarkdown p { color: #1e3a5f !important; font-weight: 700; }

      /* ── DataFrames ── */
      [data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }

      /* ── Divider ── */
      hr { border-color: #cbd5e1 !important; }

      /* ── Error analysis section labels ── */
      .error-section {
        background: #ffffff;
        border-left: 4px solid #1f6feb;
        border-radius: 0 8px 8px 0;
        padding: 8px 14px;
        margin-bottom: 12px;
        color: #1e3a5f;
        font-weight: 600;
      }
    </style>
    """,
    unsafe_allow_html=True,
)
if display_mode == "CFD centerline field" and selected_field_label:
    field_name, field_unit = FIELD_OPTIONS[selected_field_label]
    if field_source == "Sampled CFD centerline" and selected_case and selected_time:
        centerline_path = cases_with_samples[selected_case] / "postProcessing" / "centerline" / selected_time / "line.xy"
        centerline = load_centerline(centerline_path)
    else:
        centerline = predict_centerline_distribution(values, centerline_model, float(surrogate_time))
    st.markdown(centerline_field_svg(centerline, radius_profile, field_name, field_unit), unsafe_allow_html=True)
else:
    st.markdown(nozzle_svg(triangles, nozzle_view or "Side"), unsafe_allow_html=True)

st.divider()

st.subheader("Surrogate prediction")
input_cols = st.columns(3)
for index, column in enumerate(INPUT_COLUMNS):
    unit = INPUT_UNITS[column]
    input_cols[index].metric(INPUT_LABELS[column], format_value(values[column], unit))

st.divider()

output_cols = st.columns(4)
for index, column in enumerate(OUTPUT_COLUMNS):
    unit = OUTPUT_UNITS[column]
    output_cols[index].metric(OUTPUT_LABELS[column], format_value(outputs[column], unit))

st.divider()

metric_rows = []
selected_model = metrics.get("selected_model", "unknown")
model_metrics = next(
    item for item in metrics.get("model_comparison", []) if item.get("name") == selected_model
)
for column in OUTPUT_COLUMNS:
    metric_rows.append(
        {
            "Output": OUTPUT_LABELS[column],
            "CV MAE": format_value(float(model_metrics["mae"][column]), OUTPUT_UNITS[column]),
            "CV R2": f"{float(model_metrics['r2'][column]):.6f}",
        }
    )

left, right = st.columns([2, 1])
with left:
    st.subheader("Selected model")
    st.dataframe(pd.DataFrame(metric_rows), hide_index=True, width="stretch")

with right:
    st.subheader("Training set")
    st.metric("Model", selected_model)
    st.metric("Rows", f"{metrics.get('rows', 0)} good CFD cases")
    st.metric("CV folds", metrics.get("cv_splits", 0))

st.divider()
st.subheader("Centerline U/p/T field surrogate")
field_model_metrics = next(
    item for item in centerline_metrics.get("model_comparison", [])
    if item.get("name") == centerline_metrics.get("selected_model")
)
field_rows = [
    {
        "Output": "Velocity distribution",
        "Grouped CV MAE": format_value(float(field_model_metrics["mae"]["U_mag_m_s"]), "m/s"),
        "Grouped CV R2": f"{float(field_model_metrics['r2']['U_mag_m_s']):.6f}",
    },
    {
        "Output": "Pressure distribution",
        "Grouped CV MAE": format_value(float(field_model_metrics["mae"]["p_Pa"]), "Pa"),
        "Grouped CV R2": f"{float(field_model_metrics['r2']['p_Pa']):.6f}",
    },
    {
        "Output": "Temperature distribution",
        "Grouped CV MAE": format_value(float(field_model_metrics["mae"]["T_K"]), "K"),
        "Grouped CV R2": f"{float(field_model_metrics['r2']['T_K']):.6f}",
    },
]
st.dataframe(pd.DataFrame(field_rows), hide_index=True, width="stretch")

# ── Error Analysis ─────────────────────────────────────────────────────────────
VERIFICATION_PATH = ROOT / "Results" / "surrogate_verification_38_good.csv"
CENTERLINE_COMPARISON_PATH = ROOT / "Results" / "centerline_unseen_001_UPT_comparison.csv"

st.divider()
st.header("Error Analysis")

# ── 1. Scatter: Actual vs Predicted (scalar outlet outputs) ────────────────────
st.subheader("1 · Actual vs Predicted — scalar outlet outputs")

if VERIFICATION_PATH.exists():
    vdf = pd.read_csv(VERIFICATION_PATH)

    scalar_outputs = [
        ("outlet_U_mag_m_s", "Velocity (m/s)"),
        ("outlet_T_K",        "Temperature (K)"),
        ("outlet_p_Pa",       "Pressure (Pa)"),
        ("outlet_rho_kg_m3",  "Density (kg/m³)"),
    ]

    scatter_cols = st.columns(4)
    for col_widget, (col_name, label) in zip(scatter_cols, scalar_outputs):
        actual    = vdf[f"actual_{col_name}"]
        predicted = vdf[f"predicted_{col_name}"]
        lo = float(min(actual.min(), predicted.min()))
        hi = float(max(actual.max(), predicted.max()))
        chart_df = pd.DataFrame({
            "Actual":    actual,
            "Predicted": predicted,
        })
        col_widget.markdown(f"**{label}**")
        col_widget.scatter_chart(chart_df, x="Actual", y="Predicted", height=280)
        mae = float((actual - predicted).abs().mean())
        r2  = float(1 - ((actual - predicted)**2).sum() / ((actual - actual.mean())**2).sum())
        col_widget.caption(f"MAE {mae:.4g} · R² {r2:.6f}")
else:
    st.info(f"Verification file not found: {VERIFICATION_PATH}")

# ── 2. Centerline CFD vs Surrogate overlay ─────────────────────────────────────
st.divider()
st.subheader("2 · Centerline CFD vs Surrogate — field profiles")

if CENTERLINE_COMPARISON_PATH.exists():
    cdf = pd.read_csv(CENTERLINE_COMPARISON_PATH)

    centerline_fields = [
        ("cfd_U_mag_m_s", "surrogate_U_mag_m_s", "Velocity magnitude (m/s)"),
        ("cfd_p_Pa",      "surrogate_p_Pa",       "Pressure (Pa)"),
        ("cfd_T_K",       "surrogate_T_K",        "Temperature (K)"),
    ]

    for cfd_col, surr_col, label in centerline_fields:
        st.markdown(f"**{label}**")
        line_df = pd.DataFrame({
            "x (m)":     cdf["x_m"],
            "CFD":       cdf[cfd_col],
            "Surrogate": cdf[surr_col],
        }).set_index("x (m)")
        st.line_chart(line_df, height=220)
else:
    st.info(f"Centerline comparison file not found: {CENTERLINE_COMPARISON_PATH}")

# ── 3. Pointwise % error along centerline ──────────────────────────────────────
st.divider()
st.subheader("3 · Pointwise % error along centerline")

if CENTERLINE_COMPARISON_PATH.exists():
    error_fields = [
        ("pct_error_U_mag_m_s", "Velocity % error"),
        ("pct_error_p_Pa",      "Pressure % error"),
        ("pct_error_T_K",       "Temperature % error"),
    ]
    err_df = pd.DataFrame({"x (m)": cdf["x_m"]})
    for col_name, label in error_fields:
        err_df[label] = cdf[col_name].abs()
    st.line_chart(err_df.set_index("x (m)"), height=260)
    st.caption("Absolute percentage error |surrogate − CFD| / CFD × 100 along the nozzle centreline.")

# ── 4. Error histogram — scalar outlet outputs ─────────────────────────────────
st.divider()
st.subheader("4 · Error distribution — scalar outlet outputs")

if VERIFICATION_PATH.exists():
    hist_cols = st.columns(4)
    for col_widget, (col_name, label) in zip(hist_cols, scalar_outputs):
        errors = vdf[f"abs_error_{col_name}"]
        import numpy as np
        counts, bin_edges = np.histogram(errors, bins=12)
        bin_centers = [f"{(bin_edges[i] + bin_edges[i+1]) / 2:.4g}" for i in range(len(counts))]
        hist_df = pd.DataFrame({"error": bin_centers, "count": counts})
        col_widget.markdown(f"**{label}**")
        col_widget.bar_chart(hist_df.set_index("error"), height=240)
        col_widget.caption(
            f"Mean {float(errors.mean()):.4g} · Max {float(errors.max()):.4g}"
        )


