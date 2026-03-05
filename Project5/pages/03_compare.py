"""
pages/03_compare.py — So Sánh Quốc Gia & Đông Nam Á
"""

import dash
from dash import dcc, html, callback, Input, Output
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import sys, os
def hex_to_rgba(hex_color, alpha=0.13):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data_loader import *

dash.register_page(__name__, path="/compare", name="So Sánh", order=2)

METRICS_OPTS = [
    {"label": "Ca nhiễm / 1M dân",   "value": "total_cases_per_million"},
    {"label": "Tử vong / 1M dân",    "value": "total_deaths_per_million"},
    {"label": "Tiêm đủ liều (%)",     "value": "people_fully_vaccinated_per_hundred"},
    {"label": "GDP / đầu người",      "value": "gdp_per_capita"},
    {"label": "Chỉ số HDI",           "value": "human_development_index"},
    {"label": "Giường bệnh / 1K dân","value": "hospital_beds_per_thousand"},
]

layout = html.Div([
    html.Div([
        html.H1("SO SÁNH", className="page-title"),
        html.P("Phân tích so sánh giữa các quốc gia & khu vực Đông Nam Á", className="page-subtitle"),
    ], className="page-header"),

    # Tabs: ĐNA vs Toàn cầu
    dcc.Tabs(id="cmp-tabs", value="sea", className="dash-tabs", children=[
        dcc.Tab(label="🌏  Đông Nam Á", value="sea",   className="dash-tab", selected_className="dash-tab--selected"),
        dcc.Tab(label="🌍  Toàn Cầu",  value="global", className="dash-tab", selected_className="dash-tab--selected"),
    ]),

    html.Div(id="cmp-tab-content"),
    dcc.Interval(id="cmp-init", interval=1, n_intervals=0, max_intervals=1),

], className="page-content")


@callback(Output("cmp-tab-content", "children"), Input("cmp-tabs", "value"))
def render_tab(tab):
    if tab == "sea":
        return sea_layout()
    return global_layout()


def sea_layout():
    return html.Div([
        # Bar race - ca nhiễm ĐNA
        html.Div([
            html.Div([
                html.Div("Ca Nhiễm / 1M Dân — So Sánh ĐNA", className="chart-title"),
                dcc.Graph(id="sea-bar", config={"displayModeBar": False}),
            ], className="chart-panel col-7"),
            html.Div([
                html.Div("Tỷ Lệ Tử Vong (CFR) — ĐNA", className="chart-title"),
                dcc.Graph(id="sea-cfr", config={"displayModeBar": False}),
            ], className="chart-panel col-5"),
        ], className="charts-row"),

        html.Div([
            html.Div("Xu Hướng Ca Nhiễm — 8 Nước ĐNA", className="chart-title"),
            dcc.Graph(id="sea-timeline", config={"displayModeBar": False}),
        ], className="chart-panel full-width"),

        html.Div([
            html.Div([
                html.Div("Vaccine vs Tử Vong — Scatter ĐNA", className="chart-title"),
                dcc.Graph(id="sea-scatter", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
            html.Div([
                html.Div("Radar Chart — Đặc Trưng ĐNA", className="chart-title"),
                dcc.Graph(id="sea-radar", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
        ], className="charts-row"),
    ])


def global_layout():
    return html.Div([
        html.Div([
            html.Div([
                html.Label("Trục X", className="ctrl-label"),
                dcc.Dropdown(id="gl-x", options=METRICS_OPTS,
                    value="gdp_per_capita", clearable=False, className="ctrl-dropdown"),
            ], className="ctrl-group"),
            html.Div([
                html.Label("Trục Y", className="ctrl-label"),
                dcc.Dropdown(id="gl-y", options=METRICS_OPTS,
                    value="total_cases_per_million", clearable=False, className="ctrl-dropdown"),
            ], className="ctrl-group"),
        ], className="controls-bar"),

        html.Div([
            html.Div("Scatter Plot — Toàn Cầu", className="chart-title"),
            dcc.Graph(id="gl-scatter", config={"displayModeBar": True}),
        ], className="chart-panel full-width"),

        html.Div([
            html.Div([
                html.Div("Top 20 Ca Nhiễm / 1M Dân", className="chart-title"),
                dcc.Graph(id="gl-top-cases", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
            html.Div([
                html.Div("Top 20 Tỷ Lệ Tiêm Chủng (%)", className="chart-title"),
                dcc.Graph(id="gl-top-vax", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
        ], className="charts-row"),
    ])


# ── SEA CALLBACKS ─────────────────────────────────────────────
@callback(Output("sea-bar","figure"), Input("cmp-tabs","value"))
def sea_bar(_):
    df = load_sea_latest()
    col = "total_cases_per_million"
    if col not in df.columns: return go.Figure()
    df = df.sort_values(col, ascending=True)
    colors = [COLORS["vietnam"] if c == "Vietnam" else COLORS["accent"] for c in df["location"]]
    fig = go.Figure(go.Bar(
        x=df[col], y=df["location"], orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>%{x:,.0f} / 1M dân<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=320)
    return fig


@callback(Output("sea-cfr","figure"), Input("cmp-tabs","value"))
def sea_cfr(_):
    df = load_sea_latest().copy()
    df["cfr"] = (df["total_deaths"] / df["total_cases"].clip(lower=1) * 100).round(3)
    df = df.sort_values("cfr", ascending=False)
    colors = [COLORS["accent2"] if c == "Vietnam" else COLORS["accent3"] for c in df["location"]]
    fig = go.Figure(go.Bar(
        x=df["location"], y=df["cfr"],
        marker_color=colors,
        hovertemplate="<b>%{x}</b><br>CFR: %{y:.3f}%<extra></extra>",
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=320, yaxis_title="CFR (%)")
    return fig


@callback(Output("sea-timeline","figure"), Input("cmp-tabs","value"))
def sea_timeline(_):
    df = load_sea()
    col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"
    fig = go.Figure()
    for i, country in enumerate(SOUTHEAST_ASIA):
        sub = df[df["location"] == country]
        if sub.empty: continue
        clr = COLORS["vietnam"] if country == "Vietnam" else COUNTRY_COLORS[i % len(COUNTRY_COLORS)]
        fig.add_trace(go.Scatter(
            x=sub["date"], y=sub[col], mode="lines",
            name=country,
            line=dict(color=clr, width=2.5 if country=="Vietnam" else 1.5),
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=320, hovermode="x unified")
    return fig


@callback(Output("sea-scatter","figure"), Input("cmp-tabs","value"))
def sea_scatter(_):
    df = load_sea_latest().copy()
    x_col = "people_fully_vaccinated_per_hundred"
    y_col = "total_deaths_per_million"
    if x_col not in df.columns or y_col not in df.columns: return go.Figure()
    fig = go.Figure()
    for i, row in df.iterrows():
        clr = COLORS["vietnam"] if row["location"]=="Vietnam" else COLORS["accent"]
        fig.add_trace(go.Scatter(
            x=[row.get(x_col,0)], y=[row.get(y_col,0)],
            mode="markers+text", name=row["location"],
            marker=dict(size=16, color=clr, line=dict(width=1, color=COLORS["border"])),
            text=[row["location"]], textposition="top center",
            textfont=dict(size=9),
        ))
    fig.update_layout(**PLOTLY_LAYOUT, height=320,
                      xaxis_title="Tiêm đủ liều (%)", yaxis_title="Tử vong / 1M",
                      showlegend=False)
    return fig


@callback(Output("sea-radar","figure"), Input("cmp-tabs","value"))
def sea_radar(_):
    df = load_sea_latest()
    cats = ["total_cases_per_million","total_deaths_per_million",
            "people_fully_vaccinated_per_hundred","gdp_per_capita",
            "human_development_index"]
    cats_exist = [c for c in cats if c in df.columns]
    if len(cats_exist) < 3: return go.Figure()

    df_r = df.set_index("location")[cats_exist].copy()
    df_norm = (df_r - df_r.min()) / (df_r.max() - df_r.min() + 1e-9)
    labels = ["Ca/1M","Tử/1M","Vaccine%","GDP","HDI"][:len(cats_exist)]

    fig = go.Figure()
    for i, country in enumerate(SOUTHEAST_ASIA):
        if country not in df_norm.index: continue
        vals = df_norm.loc[country].tolist()
        vals += [vals[0]]
        clr = COLORS["vietnam"] if country=="Vietnam" else COUNTRY_COLORS[i%len(COUNTRY_COLORS)]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=labels + [labels[0]],
            name=country, mode="lines",
            line=dict(color=clr, width=2 if country=="Vietnam" else 1),
            fill="toself", fillcolor=hex_to_rgba(clr, 0.12) if clr.startswith("#") else "rgba(0,0,0,0.05)",
            opacity=0.8 if country=="Vietnam" else 0.5,
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=320,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(showticklabels=False, gridcolor=COLORS["grid"]),
            angularaxis=dict(gridcolor=COLORS["grid"]),
        ),
    )
    return fig


# ── GLOBAL CALLBACKS ──────────────────────────────────────────
@callback(Output("gl-scatter","figure"), Input("gl-x","value"), Input("gl-y","value"))
def gl_scatter(x_col, y_col):
    df = load_global_latest()
    if x_col not in df.columns or y_col not in df.columns: return go.Figure()
    df = df.dropna(subset=[x_col, y_col])
    fig = go.Figure()
    for _, row in df.iterrows():
        clr = COLORS["vietnam"] if row["location"]=="Vietnam" else COLORS["accent"]
        sz  = 12 if row["location"]=="Vietnam" else 7
        fig.add_trace(go.Scatter(
            x=[row[x_col]], y=[row[y_col]], mode="markers",
            name=row["location"], showlegend=False,
            marker=dict(size=sz, color=clr, opacity=0.75,
                        line=dict(width=1, color=COLORS["border"])),
            hovertemplate=f"<b>{row['location']}</b><br>{x_col}: {row[x_col]:,.1f}<br>{y_col}: {row[y_col]:,.1f}<extra></extra>",
        ))
    # Label Vietnam
    vn = df[df["location"]=="Vietnam"]
    if not vn.empty:
        fig.add_annotation(x=float(vn[x_col].iloc[0]), y=float(vn[y_col].iloc[0]),
                           text="🇻🇳 Vietnam", showarrow=True, arrowcolor=COLORS["vietnam"],
                           font=dict(color=COLORS["vietnam"], size=11))
    fig.update_layout(**PLOTLY_LAYOUT, height=420, xaxis_title=x_col, yaxis_title=y_col)
    return fig


@callback(Output("gl-top-cases","figure"), Input("gl-x","value"))
def gl_top_cases(_):
    df = load_global_latest()
    col = "total_cases_per_million"
    if col not in df.columns: return go.Figure()
    top = df.nlargest(20, col).sort_values(col)
    colors = [COLORS["vietnam"] if c=="Vietnam" else COLORS["accent"] for c in top["location"]]
    fig = go.Figure(go.Bar(x=top[col], y=top["location"], orientation="h", marker_color=colors))
    fig.update_layout(**PLOTLY_LAYOUT, height=380)
    return fig


@callback(Output("gl-top-vax","figure"), Input("gl-x","value"))
def gl_top_vax(_):
    df = load_global_latest()
    col = "people_fully_vaccinated_per_hundred"
    if col not in df.columns: return go.Figure()
    top = df.nlargest(20, col).sort_values(col)
    colors = [COLORS["vietnam"] if c=="Vietnam" else COLORS["accent4"] for c in top["location"]]
    fig = go.Figure(go.Bar(x=top[col], y=top["location"], orientation="h", marker_color=colors))
    fig.update_layout(**PLOTLY_LAYOUT, height=380)
    return fig