"""
pages/04_clustering.py — Phân Nhóm Quốc Gia (K-Means)
"""

import dash
from dash import dcc, html, callback, Input, Output
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
import sys, os

def hex_to_rgba(hex_color, alpha=0.13):
    """Chuyển '#rrggbb' → 'rgba(r,g,b,alpha)' để Plotly chấp nhận"""
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data_loader import *

dash.register_page(__name__, path="/clustering", name="Clustering", order=3)

CLUSTER_FEATURES = [
    "total_cases_per_million", "total_deaths_per_million",
    "people_fully_vaccinated_per_hundred",
    "gdp_per_capita", "median_age",
    "human_development_index", "hospital_beds_per_thousand",
]

CLUSTER_COLORS = ["#00d4ff","#ff6b6b","#ffd93d","#6bcb77","#c77dff","#ff9a3c"]

layout = html.Div([
    html.Div([
        html.H1("CLUSTERING", className="page-title"),
        html.P("Phân nhóm quốc gia theo đặc điểm dịch tễ — K-Means", className="page-subtitle"),
    ], className="page-header"),

    # Controls
    html.Div([
        html.Div([
            html.Label("Số Cluster (K)", className="ctrl-label"),
            dcc.Slider(id="cl-k", min=2, max=7, step=1, value=4,
                       marks={i: str(i) for i in range(2,8)},
                       className="ctrl-slider"),
        ], style={"flex":"2"}),
        html.Div([
            html.Label("Màu theo", className="ctrl-label"),
            dcc.Dropdown(id="cl-color",
                options=[{"label":"Cluster","value":"cluster"},
                         {"label":"Châu lục","value":"continent"}],
                value="cluster", clearable=False, className="ctrl-dropdown"),
        ], className="ctrl-group"),
    ], className="controls-bar"),

    # KPI row - silhouette
    html.Div(id="cl-kpi-row", className="kpi-row"),

    # PCA scatter + elbow
    html.Div([
        html.Div([
            html.Div("Phân Bố Cluster — PCA 2D", className="chart-title"),
            dcc.Graph(id="cl-pca", config={"displayModeBar": True}),
        ], className="chart-panel col-7"),
        html.Div([
            html.Div("Elbow & Silhouette", className="chart-title"),
            dcc.Graph(id="cl-elbow", config={"displayModeBar": False}),
        ], className="chart-panel col-5"),
    ], className="charts-row"),

    # Radar + heatmap
    html.Div([
        html.Div([
            html.Div("Đặc Trưng Trung Bình Mỗi Cluster — Radar", className="chart-title"),
            dcc.Graph(id="cl-radar", config={"displayModeBar": False}),
        ], className="chart-panel col-6"),
        html.Div([
            html.Div("Heatmap Đặc Trưng × Cluster", className="chart-title"),
            dcc.Graph(id="cl-heatmap", config={"displayModeBar": False}),
        ], className="chart-panel col-6"),
    ], className="charts-row"),

    # Table
    html.Div([
        html.Div("Danh Sách Quốc Gia Theo Cluster", className="chart-title"),
        html.Div(id="cl-table"),
    ], className="chart-panel full-width"),

    dcc.Store(id="cl-data"),
], className="page-content")


def run_clustering(k):
    df = load_global_latest()
    feats = [f for f in CLUSTER_FEATURES if f in df.columns]
    df_cl = df[["location","continent"] + feats].copy()

    imp = SimpleImputer(strategy="median")
    X_raw = imp.fit_transform(df_cl[feats])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    km = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = km.fit_predict(X_scaled)
    df_cl["cluster"] = labels

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    df_cl["pc1"] = X_pca[:, 0]
    df_cl["pc2"] = X_pca[:, 1]
    df_cl["pc1_var"] = round(pca.explained_variance_ratio_[0] * 100, 1)
    df_cl["pc2_var"] = round(pca.explained_variance_ratio_[1] * 100, 1)

    sil = silhouette_score(X_scaled, labels)

    # Elbow data
    inertias, sils = [], []
    for ki in range(2, 8):
        km_i = KMeans(n_clusters=ki, random_state=42, n_init=10)
        km_i.fit(X_scaled)
        inertias.append(km_i.inertia_)
        sils.append(silhouette_score(X_scaled, km_i.labels_))

    return df_cl, feats, sil, inertias, sils, X_scaled


@callback(
    Output("cl-data", "data"),
    Output("cl-kpi-row", "children"),
    Input("cl-k", "value"),
)
def update_clustering(k):
    df_cl, feats, sil, inertias, sils, _ = run_clustering(k)
    vn_cluster = df_cl[df_cl["location"]=="Vietnam"]["cluster"]
    vn_cl = int(vn_cluster.iloc[0]) if not vn_cluster.empty else "N/A"
    cl_sizes = df_cl["cluster"].value_counts().sort_index()

    kpis = [
        html.Div([
            html.Div("◎", className="kpi-icon", style={"color": COLORS["accent"]}),
            html.Div("Silhouette Score", className="kpi-label"),
            html.Div(f"{sil:.4f}", className="kpi-value", style={"color": COLORS["accent"]}),
            html.Div("(>0.5 = tốt)", className="kpi-sub"),
        ], className="kpi-card"),
        html.Div([
            html.Div("⬡", className="kpi-icon", style={"color": COLORS["accent3"]}),
            html.Div("Số Cluster", className="kpi-label"),
            html.Div(str(k), className="kpi-value", style={"color": COLORS["accent3"]}),
            html.Div("nhóm quốc gia", className="kpi-sub"),
        ], className="kpi-card"),
        html.Div([
            html.Div("🇻🇳", className="kpi-icon"),
            html.Div("Việt Nam thuộc", className="kpi-label"),
            html.Div(f"Cluster {vn_cl}", className="kpi-value",
                     style={"color": CLUSTER_COLORS[vn_cl % len(CLUSTER_COLORS)] if isinstance(vn_cl, int) else COLORS["text"]}),
            html.Div(f"{cl_sizes.get(vn_cl,0)} quốc gia cùng nhóm", className="kpi-sub"),
        ], className="kpi-card"),
    ] + [
        html.Div([
            html.Div("◈", className="kpi-icon", style={"color": CLUSTER_COLORS[c % len(CLUSTER_COLORS)]}),
            html.Div(f"Cluster {c}", className="kpi-label"),
            html.Div(str(n), className="kpi-value", style={"color": CLUSTER_COLORS[c % len(CLUSTER_COLORS)]}),
            html.Div("quốc gia", className="kpi-sub"),
        ], className="kpi-card")
        for c, n in cl_sizes.items()
    ]

    store = {
        "cluster_df": df_cl.to_dict("records"),
        "feats": feats,
        "sil": sil,
        "inertias": inertias,
        "sils": sils,
        "pc1_var": float(df_cl["pc1_var"].iloc[0]) if len(df_cl) else 0,
        "pc2_var": float(df_cl["pc2_var"].iloc[0]) if len(df_cl) else 0,
    }
    return store, kpis


@callback(Output("cl-pca","figure"), Input("cl-data","data"), Input("cl-color","value"))
def pca_chart(data, color_by):
    if not data: return go.Figure()
    df_cl = pd.DataFrame(data["cluster_df"])
    pc1_var, pc2_var = data["pc1_var"], data["pc2_var"]

    fig = go.Figure()
    if color_by == "cluster":
        groups = sorted(df_cl["cluster"].unique())
        group_col = "cluster"
        label_fn = lambda g: f"Cluster {g}"
        color_fn  = lambda g: CLUSTER_COLORS[int(g) % len(CLUSTER_COLORS)]
    else:
        groups = df_cl["continent"].dropna().unique()
        group_col = "continent"
        label_fn = lambda g: str(g)
        color_fn  = lambda g: COUNTRY_COLORS[list(groups).index(g) % len(COUNTRY_COLORS)]

    highlight = ["Vietnam","United States","China","India","Germany","Brazil",
                 "Singapore","Thailand","Indonesia"]

    for g in groups:
        sub = df_cl[df_cl[group_col] == g]
        fig.add_trace(go.Scatter(
            x=sub["pc1"], y=sub["pc2"], mode="markers",
            name=label_fn(g),
            marker=dict(size=8, color=color_fn(g), opacity=0.75,
                        line=dict(width=0.5, color=COLORS["border"])),
            hovertemplate="<b>%{text}</b><br>PC1: %{x:.2f}<br>PC2: %{y:.2f}<extra></extra>",
            text=sub["location"],
        ))

    # Annotate key countries
    for country in highlight:
        row = df_cl[df_cl["location"]==country]
        if row.empty: continue
        clr = COLORS["vietnam"] if country=="Vietnam" else COLORS["text_dim"]
        fig.add_annotation(x=float(row["pc1"].iloc[0]), y=float(row["pc2"].iloc[0]),
                           text=country, showarrow=False,
                           font=dict(size=8, color=clr), xshift=8)

    fig.update_layout(**PLOTLY_LAYOUT, height=380,
                      xaxis_title=f"PC1 ({pc1_var}%)",
                      yaxis_title=f"PC2 ({pc2_var}%)")
    return fig


@callback(Output("cl-elbow","figure"), Input("cl-data","data"), Input("cl-k","value"))
def elbow_chart(data, k):
    if not data: return go.Figure()
    inertias = data["inertias"]
    sils     = data["sils"]
    ks       = list(range(2, 8))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ks, y=inertias, mode="lines+markers", name="Inertia",
                             line=dict(color=COLORS["accent"], width=2),
                             marker=dict(size=6)))
    fig.add_trace(go.Scatter(x=ks, y=sils, mode="lines+markers", name="Silhouette",
                             line=dict(color=COLORS["accent3"], width=2, dash="dot"),
                             marker=dict(size=6), yaxis="y2"))
    fig.add_vline(x=k, line_dash="dash", line_color=COLORS["text_dim"], line_width=1)
    fig.update_layout(
        **PLOTLY_LAYOUT, height=280,
        yaxis2=dict(overlaying="y", side="right", showgrid=False, color=COLORS["accent3"]),
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


@callback(Output("cl-radar","figure"), Input("cl-data","data"))
def radar_chart(data):
    if not data: return go.Figure()
    df_cl = pd.DataFrame(data["cluster_df"])
    feats = data["feats"]
    short = ["Ca/1M","Tử/1M","Vaccine%","GDP","Tuổi TV","HDI","Giường/1K"][:len(feats)]

    profile = df_cl.groupby("cluster")[feats].mean()
    norm = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)

    fig = go.Figure()
    for c in sorted(profile.index):
        vals = norm.loc[c].tolist() + [norm.loc[c].tolist()[0]]
        clr  = CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)]
        fig.add_trace(go.Scatterpolar(
            r=vals, theta=short + [short[0]],
            name=f"Cluster {c}", mode="lines",
            line=dict(color=clr, width=2),
            fill="toself",
            fillcolor=hex_to_rgba(clr, 0.13),
        ))
    fig.update_layout(
        **PLOTLY_LAYOUT, height=340,
        polar=dict(bgcolor="rgba(0,0,0,0)",
                   radialaxis=dict(showticklabels=False, gridcolor=COLORS["grid"]),
                   angularaxis=dict(gridcolor=COLORS["grid"])),
    )
    return fig


@callback(Output("cl-heatmap","figure"), Input("cl-data","data"))
def heatmap_chart(data):
    if not data: return go.Figure()
    df_cl  = pd.DataFrame(data["cluster_df"])
    feats  = data["feats"]
    profile = df_cl.groupby("cluster")[feats].mean()
    norm    = (profile - profile.min()) / (profile.max() - profile.min() + 1e-9)
    short   = ["Ca/1M","Tử/1M","Vaccine%","GDP","Tuổi","HDI","Giường"][:len(feats)]

    fig = go.Figure(go.Heatmap(
        z=norm.values, x=short, y=[f"C{c}" for c in norm.index],
        colorscale=[[0,COLORS["bg"]],[0.5,"#0066aa"],[1.0,COLORS["accent"]]],
        hovertemplate="Cluster %{y} — %{x}<br>Score: %{z:.2f}<extra></extra>",
        showscale=True,
    ))
    fig.update_layout(**PLOTLY_LAYOUT, height=280)
    return fig


@callback(Output("cl-table","children"), Input("cl-data","data"))
def cluster_table(data):
    if not data: return html.Div()
    df_cl = pd.DataFrame(data["cluster_df"])
    rows  = []
    for c in sorted(df_cl["cluster"].unique()):
        countries = df_cl[df_cl["cluster"]==c]["location"].sort_values().tolist()
        clr = CLUSTER_COLORS[int(c) % len(CLUSTER_COLORS)]
        rows.append(html.Div([
            html.Div(f"Cluster {c}", className="cl-table-header",
                     style={"borderLeft": f"3px solid {clr}", "color": clr}),
            html.Div([
                html.Span(
                    country,
                    className="cl-country-tag vn-tag" if country == "Vietnam" else "cl-country-tag",
                )
                for country in countries
            ], className="cl-country-list"),
        ], className="cl-table-row"))
    return html.Div(rows)