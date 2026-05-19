#!/usr/bin/env python3
"""Create an HTML parity/error report for surrogate verification results."""

from __future__ import annotations

import argparse
import html
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VERIFICATION = ROOT / "Results" / "surrogate_verification_38_good.csv"
DEFAULT_REPORT = ROOT / "Results" / "surrogate_verification_38_good_report.html"

OUTPUTS = [
    ("outlet_U_mag_m_s", "Outlet velocity magnitude", "m/s"),
    ("outlet_T_K", "Outlet temperature", "K"),
    ("outlet_p_Pa", "Outlet pressure", "Pa"),
    ("outlet_rho_kg_m3", "Outlet density", "kg/m3"),
]


def scale(value: float, lower: float, upper: float, start: float, end: float) -> float:
    if upper == lower:
        return (start + end) / 2
    return start + (value - lower) * (end - start) / (upper - lower)


def parity_svg(data: pd.DataFrame, output: str) -> str:
    actual = data[f"actual_{output}"]
    predicted = data[f"predicted_{output}"]
    lower = float(min(actual.min(), predicted.min()))
    upper = float(max(actual.max(), predicted.max()))
    pad = (upper - lower) * 0.05 or 1.0
    lower -= pad
    upper += pad

    width = 460
    height = 320
    left = 54
    right = width - 18
    top = 18
    bottom = height - 48

    points = []
    for _, row in data.iterrows():
        x = scale(float(row[f"actual_{output}"]), lower, upper, left, right)
        y = scale(float(row[f"predicted_{output}"]), lower, upper, bottom, top)
        title = html.escape(str(row["case_id"]))
        points.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.6"><title>{title}</title></circle>')

    return f"""
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Parity plot for {html.escape(output)}">
  <rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="#ffffff" />
  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{top}" class="ideal" />
  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="axis" />
  <line x1="{left}" y1="{bottom}" x2="{left}" y2="{top}" class="axis" />
  <text x="{(left + right) / 2:.1f}" y="{height - 12}" text-anchor="middle">CFD actual</text>
  <text x="15" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 15 {(top + bottom) / 2:.1f})" text-anchor="middle">Surrogate predicted</text>
  <text x="{left}" y="{height - 30}" text-anchor="start">{lower:.4g}</text>
  <text x="{right}" y="{height - 30}" text-anchor="end">{upper:.4g}</text>
  <text x="{left - 8}" y="{bottom}" text-anchor="end">{lower:.4g}</text>
  <text x="{left - 8}" y="{top + 4}" text-anchor="end">{upper:.4g}</text>
  <g class="points">
    {''.join(points)}
  </g>
</svg>
"""


def error_svg(data: pd.DataFrame, output: str) -> str:
    values = data[f"error_{output}"].astype(float)
    max_abs = float(values.abs().max()) or 1.0

    width = 460
    height = 220
    left = 54
    right = width - 18
    top = 18
    bottom = height - 38
    zero_y = scale(0.0, -max_abs, max_abs, bottom, top)

    bars = []
    bar_width = (right - left) / max(len(values), 1)
    for index, (_, row) in enumerate(data.iterrows()):
        value = float(row[f"error_{output}"])
        x = left + index * bar_width + 1
        y = scale(value, -max_abs, max_abs, bottom, top)
        bar_top = min(y, zero_y)
        bar_height = abs(y - zero_y)
        title = html.escape(f"{row['case_id']}: {value:.6g}")
        class_name = "pos" if value >= 0 else "neg"
        bars.append(
            f'<rect class="{class_name}" x="{x:.2f}" y="{bar_top:.2f}" '
            f'width="{max(bar_width - 2, 1):.2f}" height="{bar_height:.2f}"><title>{title}</title></rect>'
        )

    return f"""
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Error plot for {html.escape(output)}">
  <rect x="0" y="0" width="{width}" height="{height}" rx="6" fill="#ffffff" />
  <line x1="{left}" y1="{zero_y:.2f}" x2="{right}" y2="{zero_y:.2f}" class="ideal" />
  <line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" class="axis" />
  <line x1="{left}" y1="{bottom}" x2="{left}" y2="{top}" class="axis" />
  <text x="{(left + right) / 2:.1f}" y="{height - 10}" text-anchor="middle">Case index</text>
  <text x="15" y="{(top + bottom) / 2:.1f}" transform="rotate(-90 15 {(top + bottom) / 2:.1f})" text-anchor="middle">Prediction error</text>
  <text x="{left - 8}" y="{top + 4}" text-anchor="end">+{max_abs:.3g}</text>
  <text x="{left - 8}" y="{bottom}" text-anchor="end">-{max_abs:.3g}</text>
  <g>
    {''.join(bars)}
  </g>
</svg>
"""


def metric_row(data: pd.DataFrame, output: str, label: str, unit: str) -> str:
    abs_error = data[f"abs_error_{output}"].astype(float)
    pct_error = data[f"pct_error_{output}"].astype(float)
    worst_index = int(abs_error.idxmax())
    worst_case = html.escape(str(data.loc[worst_index, "case_id"]))
    return (
        "<tr>"
        f"<td>{html.escape(label)}</td>"
        f"<td>{abs_error.mean():.6g} {html.escape(unit)}</td>"
        f"<td>{abs_error.max():.6g} {html.escape(unit)}</td>"
        f"<td>{pct_error.mean():.6g}%</td>"
        f"<td>{pct_error.max():.6g}%</td>"
        f"<td>{worst_case}</td>"
        "</tr>"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verification", type=Path, default=DEFAULT_VERIFICATION)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args()

    data = pd.read_csv(args.verification)
    sections = []
    metric_rows = []
    for output, label, unit in OUTPUTS:
        metric_rows.append(metric_row(data, output, label, unit))
        sections.append(
            f"""
<section>
  <h2>{html.escape(label)}</h2>
  <div class="plots">
    <figure>
      <figcaption>Parity</figcaption>
      {parity_svg(data, output)}
    </figure>
    <figure>
      <figcaption>Error by case</figcaption>
      {error_svg(data, output)}
    </figure>
  </div>
</section>
"""
        )

    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Nozzle Surrogate Verification Report</title>
  <style>
    body {{
      margin: 0;
      font-family: Arial, Helvetica, sans-serif;
      color: #20242a;
      background: #f5f7fa;
    }}
    main {{
      max-width: 1080px;
      margin: 0 auto;
      padding: 28px 22px 44px;
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 700;
    }}
    h2 {{
      margin: 30px 0 12px;
      font-size: 20px;
    }}
    p {{
      margin: 0 0 18px;
      color: #52606d;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: #fff;
      border: 1px solid #d9e0e8;
    }}
    th, td {{
      padding: 10px 12px;
      border-bottom: 1px solid #e4e9ef;
      text-align: left;
      font-size: 14px;
    }}
    th {{
      background: #ecf1f6;
      font-weight: 700;
    }}
    .plots {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 16px;
    }}
    figure {{
      margin: 0;
      background: #fff;
      border: 1px solid #d9e0e8;
      padding: 12px;
    }}
    figcaption {{
      margin-bottom: 8px;
      font-weight: 700;
      color: #374151;
    }}
    svg {{
      width: 100%;
      height: auto;
      display: block;
    }}
    text {{
      fill: #52606d;
      font-size: 11px;
    }}
    .axis {{
      stroke: #8996a3;
      stroke-width: 1;
    }}
    .ideal {{
      stroke: #1f6feb;
      stroke-width: 1.4;
      stroke-dasharray: 4 4;
    }}
    .points circle {{
      fill: #1f6feb;
      opacity: 0.78;
    }}
    .pos {{
      fill: #0f766e;
      opacity: 0.8;
    }}
    .neg {{
      fill: #b42318;
      opacity: 0.8;
    }}
  </style>
</head>
<body>
<main>
  <h1>Nozzle Surrogate Verification Report</h1>
  <p>Saved-model verification against {len(data)} selected CFD rows from {html.escape(str(args.verification))}.</p>
  <table>
    <thead>
      <tr>
        <th>Output</th>
        <th>Mean abs error</th>
        <th>Max abs error</th>
        <th>Mean percent error</th>
        <th>Max percent error</th>
        <th>Worst case</th>
      </tr>
    </thead>
    <tbody>
      {''.join(metric_rows)}
    </tbody>
  </table>
  {''.join(sections)}
</main>
</body>
</html>
"""

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(document)
    print(f"Wrote verification report to {args.report}")


if __name__ == "__main__":
    main()
