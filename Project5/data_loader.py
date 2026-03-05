"""
data_loader.py — Tải & xử lý dữ liệu dùng chung cho toàn dashboard
"""

import os
import pandas as pd
import numpy as np
from functools import lru_cache

# Thư mục dữ liệu — điều chỉnh nếu cần
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "covid19_data")

SOUTHEAST_ASIA = [
    "Vietnam", "Thailand", "Indonesia", "Philippines",
    "Malaysia", "Singapore", "Myanmar", "Cambodia",
]

# ── PLOTLY THEME ──────────────────────────────────────────────
COLORS = {
    "bg":        "#0a0e1a",
    "bg2":       "#0f1629",
    "panel":     "#131c35",
    "border":    "#1e2d4f",
    "accent":    "#00d4ff",
    "accent2":   "#ff6b6b",
    "accent3":   "#ffd93d",
    "accent4":   "#6bcb77",
    "text":      "#e8edf5",
    "text_dim":  "#7a8aad",
    "vietnam":   "#da251d",
    "grid":      "#1a2540",
}

PLOTLY_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color=COLORS["text"], size=12),
    xaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], showline=False),
    yaxis=dict(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"], showline=False),
    legend=dict(bgcolor="rgba(0,0,0,0)", bordercolor=COLORS["border"]),
    margin=dict(l=40, r=20, t=40, b=40),
    hoverlabel=dict(bgcolor=COLORS["panel"], font_color=COLORS["text"], bordercolor=COLORS["border"]),
)

COUNTRY_COLORS = [
    "#00d4ff","#ff6b6b","#ffd93d","#6bcb77",
    "#c77dff","#ff9a3c","#4fc3f7","#f06292",
]

# ── DATA LOADERS ──────────────────────────────────────────────
@lru_cache(maxsize=1)
def load_vietnam():
    path = os.path.join(DATA_DIR, "vietnam_full_timeseries.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy: {path}")
    df = pd.read_csv(path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
    df = _fill_numeric(df)
    return df

@lru_cache(maxsize=1)
def load_global_timeseries():
    path = os.path.join(DATA_DIR, "global_cases_deaths_timeseries.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy: {path}")
    df = pd.read_csv(path, parse_dates=["date"])
    df = _fill_numeric(df)
    return df

@lru_cache(maxsize=1)
def load_global_latest():
    path = os.path.join(DATA_DIR, "global_latest_by_country.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Không tìm thấy: {path}")
    df = pd.read_csv(path)
    df = _fill_numeric(df)
    return df

@lru_cache(maxsize=1)
def load_sea():
    df = load_global_timeseries()
    return df[df["location"].isin(SOUTHEAST_ASIA)].copy()

def load_sea_latest():
    df = load_global_latest()
    return df[df["location"].isin(SOUTHEAST_ASIA)].copy()

def _fill_numeric(df):
    num_cols = df.select_dtypes(include="number").columns
    df[num_cols] = df[num_cols].fillna(0)
    return df

# ── KPI HELPERS ───────────────────────────────────────────────
def get_vietnam_kpis():
    df = load_vietnam()
    last = df.iloc[-1]
    prev = df.iloc[-8] if len(df) > 8 else df.iloc[0]

    def pct_change(curr, old):
        if old == 0: return 0.0
        return round((curr - old) / old * 100, 1)

    return {
        "total_cases":   int(last.get("total_cases", 0)),
        "total_deaths":  int(last.get("total_deaths", 0)),
        "total_vax":     int(last.get("total_vaccinations", 0)),
        "fully_vax_pct": round(float(last.get("people_fully_vaccinated_per_hundred", 0)), 1),
        "cfr":           round(float(last.get("total_deaths", 0)) / max(float(last.get("total_cases", 1)), 1) * 100, 2),
        "new_cases_7d":  int(df["new_cases"].tail(7).sum()),
        "new_cases_chg": pct_change(
            df["new_cases"].tail(7).sum(),
            df["new_cases"].iloc[-14:-7].sum()
        ),
        "last_date":     str(last["date"])[:10],
    }

def get_global_kpis():
    df = load_global_latest()
    return {
        "total_cases":  int(df["total_cases"].sum()),
        "total_deaths": int(df["total_deaths"].sum()),
        "countries":    int(df["location"].nunique()),
        "avg_vax_pct":  round(float(df["people_fully_vaccinated_per_hundred"].mean()), 1),
    }