"""
pages/01_overview.py — Trang Tổng Quan KPI
"""

import dash
from dash import dcc, html, callback, Input, Output
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data_loader import *

dash.register_page(__name__, path="/", name="Tổng Quan", order=0)

# ── KPI CARD ──────────────────────────────────────────────────
def kpi_card(icon, label, value, sub=None, color=COLORS["accent"], delta=None):
    delta_el = html.Span()
    if delta is not None:
        arrow = "▲" if delta >= 0 else "▼"
        clr   = COLORS["accent2"] if delta >= 0 else COLORS["accent4"]
        delta_el = html.Span(f"{arrow} {abs(delta)}% vs tuần trước",
                             style={"color": clr, "fontSize": "11px", "marginTop": "4px", "display": "block"})
    return html.Div([
        html.Div(icon,  className="kpi-icon", style={"color": color}),
        html.Div(label, className="kpi-label"),
        html.Div(value, className="kpi-value", style={"color": color}),
        delta_el,
        html.Div(sub,   className="kpi-sub") if sub else html.Span(),
    ], className="kpi-card")

def fmt(n):
    if n >= 1_000_000: return f"{n/1_000_000:.2f}M"
    if n >= 1_000:     return f"{n/1_000:.1f}K"
    return str(n)

# ── LAYOUT ────────────────────────────────────────────────────
layout = html.Div([

    # Page header
    html.Div([
        html.Div([
            html.H1("TỔNG QUAN", className="page-title"),
            html.P("Số liệu tích lũy toàn cầu & Việt Nam", className="page-subtitle"),
        ]),
        html.Div(id="ov-last-update", className="last-update"),
    ], className="page-header"),

    # ── SECTION: Việt Nam ─────────────────────────────────────
    html.Div("🇻🇳  VIỆT NAM", className="section-title"),
    html.Div(id="vn-kpi-row", className="kpi-row"),

    # ── SECTION: Toàn Cầu ─────────────────────────────────────
    html.Div("🌍  TOÀN CẦU", className="section-title"),
    html.Div(id="gl-kpi-row", className="kpi-row"),

    html.Hr(className="section-divider"),

    # ── CHARTS ROW ────────────────────────────────────────────
    html.Div([
        # Biểu đồ làn sóng VN
        html.Div([
            html.Div("Làn Sóng Dịch — Việt Nam", className="chart-title"),
            dcc.Graph(id="ov-wave-chart", config={"displayModeBar": False}),
        ], className="chart-panel col-7"),

        # Vaccine donut
        html.Div([
            html.Div("Tỷ Lệ Tiêm Chủng", className="chart-title"),
            dcc.Graph(id="ov-vax-donut", config={"displayModeBar": False}),
        ], className="chart-panel col-5"),

    ], className="charts-row"),

    # ── TOP COUNTRIES BAR ─────────────────────────────────────
    html.Div([
        html.Div("Top 15 Quốc Gia — Tổng Ca Nhiễm", className="chart-title"),
        dcc.Graph(id="ov-top-countries", config={"displayModeBar": False}),
    ], className="chart-panel full-width"),

    # Interval refresh (mỗi 60s nếu dữ liệu live)
    dcc.Interval(id="ov-interval", interval=60_000, n_intervals=0),

], className="page-content")


# ── CALLBACKS ─────────────────────────────────────────────────
@callback(
    Output("vn-kpi-row", "children"),
    Output("gl-kpi-row", "children"),
    Output("ov-last-update", "children"),
    Input("ov-interval", "n_intervals"),
)
def update_kpis(_):
    vn = get_vietnam_kpis()
    gl = get_global_kpis()

    vn_cards = [
        kpi_card("⬡", "Tổng Ca Nhiễm",  fmt(vn["total_cases"]),  "tích lũy",        COLORS["accent"]),
        kpi_card("◈", "Tổng Tử Vong",   fmt(vn["total_deaths"]), f"CFR {vn['cfr']}%", COLORS["accent2"]),
        kpi_card("◉", "Tổng Mũi Tiêm",  fmt(vn["total_vax"]),   "liều tiêm",        COLORS["accent3"]),
        kpi_card("◎", "Tiêm Đủ Liều",   f"{vn['fully_vax_pct']}%","/ 100 dân",       COLORS["accent4"]),
        kpi_card("◆", "Ca Mới 7 Ngày",  fmt(vn["new_cases_7d"]), "tuần này",         COLORS["accent"],
                 delta=vn["new_cases_chg"]),
    ]

    gl_cards = [
        kpi_card("⬡", "Tổng Ca Toàn Cầu", fmt(gl["total_cases"]),  "tích lũy",       COLORS["accent"]),
        kpi_card("◈", "Tổng Tử Vong",      fmt(gl["total_deaths"]), "toàn cầu",       COLORS["accent2"]),
        kpi_card("◉", "Quốc Gia",          str(gl["countries"]),    "có dữ liệu",      COLORS["accent3"]),
        kpi_card("◎", "TB Tiêm Đủ Liều",  f"{gl['avg_vax_pct']}%", "trung bình TG",   COLORS["accent4"]),
    ]

    last = f"Cập nhật: {vn['last_date']}"
    return vn_cards, gl_cards, last


@callback(Output("ov-wave-chart", "figure"), Input("ov-interval", "n_intervals"))
def wave_chart(_):
    df = load_vietnam()
    cases_col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["date"], y=df[cases_col],
        mode="lines", name="Ca nhiễm mới (TB7)",
        line=dict(color=COLORS["accent"], width=2),
        fill="tozeroy",
        fillcolor="rgba(0,212,255,0.08)",
    ))
    if "new_deaths_smoothed" in df.columns:
        fig.add_trace(go.Scatter(
            x=df["date"], y=df["new_deaths_smoothed"] * 10,
            mode="lines", name="Tử vong ×10",
            line=dict(color=COLORS["accent2"], width=1.5, dash="dot"),
            yaxis="y2",
        ))
    # Annotate waves
    waves = [("2021-05-15","Sóng 3"),("2021-08-26","Delta"),("2022-02-15","Omicron")]
    for dt, label in waves:
        fig.add_vline(x=dt, line_dash="dash", line_color=COLORS["text_dim"], line_width=1, opacity=0.5)
        fig.add_annotation(x=dt, y=1, yref="paper", text=label,
                           showarrow=False, font=dict(size=9, color=COLORS["text_dim"]),
                           xshift=5, yshift=-10)
    fig.update_layout(
        **PLOTLY_LAYOUT,
        height=300,
        showlegend=True,
        yaxis2=dict(overlaying="y", side="right", showgrid=False,
                    title="Tử vong ×10", color=COLORS["accent2"]),
    )
    return fig


@callback(Output("ov-vax-donut", "figure"), Input("ov-interval", "n_intervals"))
def vax_donut(_):
    vn  = get_vietnam_kpis()
    pct = min(vn["fully_vax_pct"], 100)

    fig = go.Figure(go.Pie(
        values=[pct, max(0, 100 - pct)],
        labels=["Tiêm đủ liều", "Chưa tiêm đủ"],
        hole=0.72,
        marker_colors=[COLORS["accent4"], COLORS["border"]],
        textinfo="none",
    ))
    fig.add_annotation(
        text=f"<b>{pct}%</b><br><span style='font-size:11px'>tiêm đủ liều</span>",
        x=0.5, y=0.5, showarrow=False, align="center",
        font=dict(size=20, color=COLORS["text"]),
    )
    layout = {**PLOTLY_LAYOUT, "height": 300, "showlegend": True}
    layout["legend"] = dict(orientation="h", y=-0.05)
    fig.update_layout(**layout)
    return fig


@callback(Output("ov-top-countries", "figure"), Input("ov-interval", "n_intervals"))
def top_countries(_):
    df = load_global_latest()
    top = df.nlargest(15, "total_cases")[["location","total_cases","total_deaths"]].copy()
    top["cfr"] = (top["total_deaths"] / top["total_cases"].clip(lower=1) * 100).round(2)
    top = top.sort_values("total_cases")

    colors = [COLORS["vietnam"] if loc == "Vietnam" else COLORS["accent"]
              for loc in top["location"]]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=top["total_cases"], y=top["location"],
        orientation="h", name="Ca nhiễm",
        marker_color=colors,
        customdata=top[["total_deaths","cfr"]].values,
        hovertemplate="<b>%{y}</b><br>Ca nhiễm: %{x:,.0f}<br>Tử vong: %{customdata[0]:,.0f}<br>CFR: %{customdata[1]:.2f}%<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=380, xaxis_title="Tổng ca nhiễm")
    return fig