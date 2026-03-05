"""
pages/02_timeseries.py — Time Series: Xu Hướng Theo Thời Gian
"""

import dash
from dash import dcc, html, callback, Input, Output
import plotly.graph_objects as go
import pandas as pd
import sys, os
def hex_to_rgba(hex_color, alpha=0.13):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data_loader import *

dash.register_page(__name__, path="/timeseries", name="Time Series", order=1)

# ── LAYOUT ────────────────────────────────────────────────────
layout = html.Div([
    html.Div([
        html.H1("TIME SERIES", className="page-title"),
        html.P("Phân tích xu hướng dịch bệnh theo thời gian", className="page-subtitle"),
    ], className="page-header"),

    # Controls
    html.Div([
        html.Div([
            html.Label("Quốc Gia", className="ctrl-label"),
            dcc.Dropdown(id="ts-country", multi=True,
                value=["Vietnam"],
                placeholder="Chọn quốc gia...",
                className="ctrl-dropdown"),
        ], className="ctrl-group"),

        html.Div([
            html.Label("Chỉ Số", className="ctrl-label"),
            dcc.Dropdown(id="ts-metric",
                options=[
                    {"label": "Ca nhiễm mới (TB 7 ngày)", "value": "new_cases_smoothed"},
                    {"label": "Tử vong mới (TB 7 ngày)",  "value": "new_deaths_smoothed"},
                    {"label": "Tổng ca nhiễm",             "value": "total_cases"},
                    {"label": "Tổng tử vong",              "value": "total_deaths"},
                    {"label": "Ca nhiễm / 1M dân",         "value": "total_cases_per_million"},
                    {"label": "Tử vong / 1M dân",          "value": "total_deaths_per_million"},
                ],
                value="new_cases_smoothed",
                clearable=False,
                className="ctrl-dropdown"),
        ], className="ctrl-group"),

        html.Div([
            html.Label("Scale", className="ctrl-label"),
            dcc.RadioItems(id="ts-scale",
                options=[{"label": "Linear", "value": "linear"},
                         {"label": "Log",    "value": "log"}],
                value="linear", inline=True, className="ctrl-radio"),
        ], className="ctrl-group"),

        html.Div([
            html.Label("Khoảng Thời Gian", className="ctrl-label"),
            dcc.RangeSlider(id="ts-range", min=0, max=1, step=1,
                            value=[0, 1], marks={}, tooltip={"always_visible": False},
                            className="ctrl-slider"),
        ], style={"flex": "2"}),

    ], className="controls-bar"),

    # Main chart
    html.Div([
        html.Div("Xu Hướng Theo Thời Gian", className="chart-title"),
        dcc.Graph(id="ts-main-chart", config={"displayModeBar": True,
                                               "modeBarButtonsToRemove": ["select2d","lasso2d"]}),
    ], className="chart-panel full-width"),

    # Row 2: Rolling avg + Growth rate
    html.Div([
        html.Div([
            html.Div("Tốc Độ Tăng Trưởng (% tuần/tuần)", className="chart-title"),
            dcc.Graph(id="ts-growth-chart", config={"displayModeBar": False}),
        ], className="chart-panel col-6"),

        html.Div([
            html.Div("Phân Phối Ca Nhiễm Mới — Violin", className="chart-title"),
            dcc.Graph(id="ts-violin-chart", config={"displayModeBar": False}),
        ], className="chart-panel col-6"),
    ], className="charts-row"),

    # Heatmap
    html.Div([
        html.Div("Heatmap Ca Nhiễm — Theo Tháng & Năm (Việt Nam)", className="chart-title"),
        dcc.Graph(id="ts-heatmap", config={"displayModeBar": False}),
    ], className="chart-panel full-width"),

    # Store for date range
    dcc.Store(id="ts-date-bounds"),
    dcc.Interval(id="ts-init", interval=1, n_intervals=0, max_intervals=1),

], className="page-content")


# ── CALLBACKS ─────────────────────────────────────────────────
@callback(
    Output("ts-country", "options"),
    Output("ts-date-bounds", "data"),
    Output("ts-range", "min"),
    Output("ts-range", "max"),
    Output("ts-range", "marks"),
    Output("ts-range", "value"),
    Input("ts-init", "n_intervals"),
)
def init_controls(_):
    df = load_global_timeseries()
    countries = sorted(df["location"].unique())
    opts = [{"label": c, "value": c} for c in countries]
    dates = sorted(df["date"].dt.strftime("%Y-%m-%d").unique())
    marks = {i: d[:7] for i, d in enumerate(dates) if i % 90 == 0}
    bounds = {"dates": dates}
    return opts, bounds, 0, len(dates)-1, marks, [0, len(dates)-1]


@callback(
    Output("ts-main-chart", "figure"),
    Input("ts-country", "value"),
    Input("ts-metric",  "value"),
    Input("ts-scale",   "value"),
    Input("ts-range",   "value"),
    Input("ts-date-bounds", "data"),
)
def update_main(countries, metric, scale, rng, bounds):
    if not countries or not bounds:
        return go.Figure()

    df = load_global_timeseries()
    dates = bounds["dates"]
    d0, d1 = dates[max(0, rng[0])], dates[min(len(dates)-1, rng[1])]
    df = df[(df["date"] >= d0) & (df["date"] <= d1)]
    df = df[df["location"].isin(countries)]

    col = metric if metric in df.columns else "new_cases_smoothed"

    fig = go.Figure()
    for i, country in enumerate(countries):
        sub = df[df["location"] == country]
        clr = COLORS["vietnam"] if country == "Vietnam" else COUNTRY_COLORS[i % len(COUNTRY_COLORS)]
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub[col],
            mode="lines", name=country,
            line=dict(color=clr, width=2 if country == "Vietnam" else 1.5),
            hovertemplate=f"<b>{country}</b><br>%{{x|%d/%m/%Y}}<br>%{{y:,.0f}}<extra></extra>",
        ))

    label_map = {
        "new_cases_smoothed": "Ca nhiễm mới TB7", "new_deaths_smoothed": "Tử vong TB7",
        "total_cases": "Tổng ca nhiễm", "total_deaths": "Tổng tử vong",
        "total_cases_per_million": "Ca / 1M dân", "total_deaths_per_million": "Tử vong / 1M",
    }
    fig.update_layout(
        **PLOTLY_LAYOUT, height=420,
        yaxis_type=scale,
        yaxis_title=label_map.get(col, col),
        hovermode="x unified",
    )
    return fig


@callback(
    Output("ts-growth-chart", "figure"),
    Input("ts-country", "value"),
)
def update_growth(countries):
    if not countries:
        return go.Figure()
    df = load_global_timeseries()
    df = df[df["location"].isin(countries)].copy()
    col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"

    fig = go.Figure()
    for i, country in enumerate(countries):
        sub = df[df["location"] == country].copy()
        sub["growth"] = sub[col].rolling(7).mean().pct_change(7) * 100
        clr = COLORS["vietnam"] if country == "Vietnam" else COUNTRY_COLORS[i % len(COUNTRY_COLORS)]
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub["growth"].clip(-100, 200),
            mode="lines", name=country,
            line=dict(color=clr, width=1.5),
            fill="tozeroy" if country == countries[0] else None,
            fillcolor="rgba(0,212,255,0.05)" if country == "Vietnam" else None,
        ))
    fig.add_hline(y=0, line_color=COLORS["text_dim"], line_dash="dash", line_width=1)
    fig.update_layout(**PLOTLY_LAYOUT, height=280, yaxis_title="Tăng trưởng (%)")
    return fig


@callback(
    Output("ts-violin-chart", "figure"),
    Input("ts-country", "value"),
)
def update_violin(countries):
    if not countries:
        return go.Figure()
    df = load_global_timeseries()
    df = df[df["location"].isin(countries)].copy()
    col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"
    df["year"] = df["date"].dt.year.astype(str)

    fig = go.Figure()
    years = sorted(df["year"].unique())
    year_colors = [COLORS["accent"], COLORS["accent3"], COLORS["accent2"], COLORS["accent4"]]
    for i, yr in enumerate(years):
        sub = df[(df["year"] == yr) & (df["location"] == countries[0])][col]
        fig.add_trace(go.Violin(
            y=sub, name=yr, box_visible=True,
            line_color=year_colors[i % len(year_colors)],
            fillcolor=hex_to_rgba(year_colors[i % len(year_colors)], 0.15),
            opacity=0.7, meanline_visible=True,
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=280,
                      yaxis_title="Ca nhiễm / ngày",
                      title=dict(text=f"Phân phối — {countries[0]}", font=dict(size=11)))
    return fig


@callback(Output("ts-heatmap", "figure"), Input("ts-init", "n_intervals"))
def update_heatmap(_):
    df = load_vietnam()
    col = "new_cases" if "new_cases" in df.columns else "new_cases_smoothed"
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month

    pivot = df.groupby(["year","month"])[col].sum().unstack(fill_value=0)
    month_names = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]

    fig = go.Figure(go.Heatmap(
        z=pivot.values,
        x=[month_names[m-1] for m in pivot.columns],
        y=pivot.index.astype(str),
        colorscale=[[0,"#0a0e1a"],[0.3,"#003d6b"],[0.6,"#0088cc"],[1.0,"#00d4ff"]],
        hovertemplate="Năm %{y} — %{x}<br>Ca nhiễm: %{z:,.0f}<extra></extra>",
        showscale=True,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=220, xaxis_title="Tháng", yaxis_title="Năm")
    return fig