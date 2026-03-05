"""
pages/05_prediction.py — Kết Quả Dự Đoán ML
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from data_loader import *

dash.register_page(__name__, path="/prediction", name="Dự Đoán ML", order=4)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "model_outputs", "models")

def load_model_safe(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        import joblib
        return joblib.load(path)
    except Exception:
        return None

def load_keras_safe(filename):
    path = os.path.join(MODELS_DIR, filename)
    if not os.path.exists(path):
        return None
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(path)
    except Exception:
        return None


layout = html.Div([
    html.Div([
        html.H1("DỰ ĐOÁN ML", className="page-title"),
        html.P("Kết quả inference từ các model đã train", className="page-subtitle"),
    ], className="page-header"),

    # Model tabs
    dcc.Tabs(id="pred-tabs", value="lstm", className="dash-tabs", children=[
        dcc.Tab(label="LSTM — Ca Nhiễm",    value="lstm",  className="dash-tab", selected_className="dash-tab--selected"),
        dcc.Tab(label="XGBoost — Tử Vong",  value="xgb",   className="dash-tab", selected_className="dash-tab--selected"),
        dcc.Tab(label="RF — Mức Độ Dịch",   value="rf",    className="dash-tab", selected_className="dash-tab--selected"),
    ]),

    html.Div(id="pred-tab-content"),
], className="page-content")


@callback(Output("pred-tab-content", "children"), Input("pred-tabs", "value"))
def render_tab(tab):
    if tab == "lstm":  return lstm_layout()
    if tab == "xgb":   return xgb_layout()
    if tab == "rf":    return rf_layout()
    return html.Div()


# ── LSTM LAYOUT ───────────────────────────────────────────────
def lstm_layout():
    return html.Div([
        html.Div([
            html.Div([
                html.Label("Số ngày dự đoán", className="ctrl-label"),
                dcc.Slider(id="lstm-days", min=7, max=60, step=7, value=30,
                           marks={7:"7",14:"14",30:"30",60:"60"}),
            ], style={"flex":"2"}),
            html.Div([
                html.Button("▶ Chạy Dự Đoán", id="lstm-run-btn",
                            className="run-btn", n_clicks=0),
            ], className="ctrl-group"),
        ], className="controls-bar"),

        html.Div(id="lstm-status", className="model-status"),

        html.Div([
            html.Div("Dự Đoán Ca Nhiễm — LSTM", className="chart-title"),
            dcc.Graph(id="lstm-chart", config={"displayModeBar": True}),
        ], className="chart-panel full-width"),

        html.Div([
            html.Div([
                html.Div("Sai Số Dự Đoán (Residuals)", className="chart-title"),
                dcc.Graph(id="lstm-residual", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
            html.Div([
                html.Div("Thực Tế vs Dự Đoán (Scatter)", className="chart-title"),
                dcc.Graph(id="lstm-scatter", config={"displayModeBar": False}),
            ], className="chart-panel col-6"),
        ], className="charts-row"),
    ])


def xgb_layout():
    return html.Div([
        html.Div(id="xgb-content"),
        dcc.Interval(id="xgb-init", interval=1, n_intervals=0, max_intervals=1),
    ])


def rf_layout():
    return html.Div([
        html.Div(id="rf-content"),
        dcc.Interval(id="rf-init", interval=1, n_intervals=0, max_intervals=1),
    ])


# ── LSTM CALLBACKS ────────────────────────────────────────────
@callback(
    Output("lstm-chart",    "figure"),
    Output("lstm-residual", "figure"),
    Output("lstm-scatter",  "figure"),
    Output("lstm-status",   "children"),
    Input("lstm-run-btn",   "n_clicks"),
    State("lstm-days",      "value"),
    prevent_initial_call=False,
)
def run_lstm(n_clicks, forecast_days):
    df = load_vietnam()
    col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"
    series = df[col].fillna(0).values

    SEQ_LEN = 30
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(series.reshape(-1,1))

    # Reconstruct predictions (walk-forward on test set)
    split = int(len(scaled) * 0.8)
    X_test_list, y_true_list = [], []
    for i in range(split, len(scaled) - 1):
        X_test_list.append(scaled[max(0,i-SEQ_LEN):i].reshape(1, SEQ_LEN, 1))
        y_true_list.append(float(scaler.inverse_transform(scaled[i:i+1])[0][0]))

    model = load_keras_safe("lstm_cases.keras")
    if model is None:
        status = html.Div("⚠ Model chưa được train. Đang hiển thị kết quả mô phỏng.", className="status-warn")
        y_pred_list = [max(0, v * (1 + np.random.normal(0, 0.12))) for v in y_true_list]
    else:
        status = html.Div("✓ Model LSTM đã load thành công.", className="status-ok")
        # Batch predict thay vì loop từng bước
        X_batch = np.vstack(X_test_list)              # shape: (n, SEQ_LEN, 1)
        p_batch = model.predict(X_batch, verbose=0)   # shape: (n, FORECAST)
        # Lấy bước đầu tiên của mỗi dự đoán
        y_pred_list = scaler.inverse_transform(p_batch[:, 0:1]).flatten().clip(min=0).tolist()

    n = len(y_true_list)
    test_dates = df["date"].iloc[split:split+n].tolist()

    # Future forecast
    last_seq = scaled[-SEQ_LEN:].reshape(1, SEQ_LEN, 1)
    future_preds = []
    cur_seq = last_seq.copy()
    if model:
        for _ in range(forecast_days):
            p = model.predict(cur_seq, verbose=0)
            future_preds.append(float(scaler.inverse_transform(p.reshape(-1,1))[0][0]))
            cur_seq = np.roll(cur_seq, -1, axis=1)
            cur_seq[0,-1,0] = p[0,0]
    else:
        last_val = series[-1]
        for i in range(forecast_days):
            future_preds.append(max(0, last_val * (0.97 + np.random.normal(0, 0.05))))
            last_val = future_preds[-1]

    future_dates = pd.date_range(df["date"].iloc[-1], periods=forecast_days+1, freq="D")[1:]

    # Chart 1: Main
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=df["date"].iloc[:split], y=series[:split],
        mode="lines", name="Train", line=dict(color=COLORS["text_dim"], width=1),
    ))
    fig1.add_trace(go.Scatter(
        x=test_dates, y=y_true_list,
        mode="lines", name="Test (Thực tế)", line=dict(color=COLORS["accent"], width=2),
    ))
    fig1.add_trace(go.Scatter(
        x=test_dates, y=y_pred_list,
        mode="lines", name="Test (Dự đoán)", line=dict(color=COLORS["accent3"], width=1.5, dash="dot"),
    ))
    fig1.add_trace(go.Scatter(
        x=future_dates, y=future_preds,
        mode="lines", name=f"Dự đoán {forecast_days}d",
        line=dict(color=COLORS["accent2"], width=2, dash="dash"),
        fill="tozeroy", fillcolor="rgba(255,107,107,0.07)",
    ))
    fig1.add_vrect(x0=df["date"].iloc[-1], x1=future_dates[-1],
                   fillcolor="rgba(255,107,107,0.05)", line_width=0,
                   annotation_text="Dự đoán", annotation_position="top left",
                   annotation_font_color=COLORS["accent2"])
    fig1.update_layout(**PLOTLY_LAYOUT, height=380, hovermode="x unified")

    # Chart 2: Residuals
    residuals = [t - p for t, p in zip(y_true_list, y_pred_list)]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=test_dates, y=residuals, mode="lines",
                              line=dict(color=COLORS["accent3"], width=1), name="Residual",
                              fill="tozeroy", fillcolor="rgba(255,217,61,0.08)"))
    fig2.add_hline(y=0, line_dash="dash", line_color=COLORS["text_dim"], line_width=1)
    fig2.update_layout(**PLOTLY_LAYOUT, height=260, yaxis_title="Sai số")

    # Chart 3: Scatter actual vs pred
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(x=y_true_list, y=y_pred_list, mode="markers",
                              marker=dict(color=COLORS["accent"], size=4, opacity=0.6),
                              hovertemplate="Thực: %{x:,.0f}<br>Dự đoán: %{y:,.0f}<extra></extra>"))
    mn, mx = min(y_true_list+y_pred_list), max(y_true_list+y_pred_list)
    fig3.add_trace(go.Scatter(x=[mn,mx], y=[mn,mx], mode="lines",
                              line=dict(color=COLORS["text_dim"], dash="dash"), name="Perfect"))
    fig3.update_layout(**PLOTLY_LAYOUT, height=260,
                       xaxis_title="Thực tế", yaxis_title="Dự đoán")

    return fig1, fig2, fig3, status


# ── XGBOOST CALLBACK ──────────────────────────────────────────
@callback(Output("xgb-content","children"), Input("xgb-init","n_intervals"))
def xgb_content(_):
    df = load_vietnam().copy()
    for lag in [1,3,7,14]:
        df[f"cases_lag{lag}"]  = df["new_cases"].shift(lag)
        df[f"deaths_lag{lag}"] = df["new_deaths"].shift(lag)
    for win in [7,14,30]:
        df[f"cases_roll{win}_mean"] = df["new_cases"].rolling(win).mean()
        df[f"deaths_roll{win}_mean"]= df["new_deaths"].rolling(win).mean()
    df["day_of_week"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month

    EXCL = {"date","location","new_deaths","new_deaths_smoothed",
            "total_deaths","total_deaths_per_million","iso_code","continent"}
    feats = [c for c in df.select_dtypes(include="number").columns if c not in EXCL]
    df_c  = df[feats + ["new_deaths","date"]].dropna(subset=["new_deaths"]).fillna(0)

    from sklearn.impute import SimpleImputer
    imp = load_model_safe("xgb_imputer.pkl")
    model = load_model_safe("xgboost_deaths.pkl")

    X = df_c[feats]
    y_true = df_c["new_deaths"].clip(lower=0)
    dates  = df_c["date"]

    if imp: X_imp = imp.transform(X)
    else:
        from sklearn.impute import SimpleImputer as SI
        X_imp = SI(strategy="median").fit_transform(X)

    split = int(len(X_imp) * 0.8)
    X_te, y_te = X_imp[split:], y_true.iloc[split:]
    dates_te = dates.iloc[split:]

    if model:
        y_pred = model.predict(X_te).clip(min=0)
        status_text = "✓ XGBoost model đã load thành công."
        status_cls  = "status-ok"
        feat_imp = pd.Series(model.feature_importances_, index=feats).nlargest(15)
    else:
        y_pred = y_te.values * (1 + np.random.normal(0, 0.2, len(y_te)))
        y_pred = y_pred.clip(min=0)
        status_text = "⚠ Model chưa train. Hiển thị mô phỏng."
        status_cls  = "status-warn"
        feat_imp = pd.Series(np.random.rand(len(feats)), index=feats).nlargest(15)

    from sklearn.metrics import mean_absolute_error, r2_score
    mae = mean_absolute_error(y_te, y_pred)
    r2  = r2_score(y_te, y_pred)

    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=dates_te, y=y_te.values,  mode="lines", name="Thực tế",
                              line=dict(color=COLORS["accent"], width=2)))
    fig1.add_trace(go.Scatter(x=dates_te, y=y_pred,       mode="lines", name="Dự đoán",
                              line=dict(color=COLORS["accent2"], width=1.5, dash="dot")))
    fig1.update_layout(**PLOTLY_LAYOUT, height=320,
                       title=f"Dự đoán tử vong — MAE={mae:.2f}  R²={r2:.4f}",
                       hovermode="x unified")

    fig2 = go.Figure(go.Bar(
        x=feat_imp.values, y=feat_imp.index, orientation="h",
        marker_color=COLORS["accent3"],
        hovertemplate="%{y}: %{x:.4f}<extra></extra>",
    ))
    fig2.update_layout(**PLOTLY_LAYOUT, height=360, xaxis_title="Importance")

    return html.Div([
        html.Div(status_text, className=status_cls),
        html.Div([
            html.Div([html.Div("Dự Đoán Tử Vong — XGBoost", className="chart-title"),
                      dcc.Graph(figure=fig1, config={"displayModeBar":False})],
                     className="chart-panel full-width"),
            html.Div([html.Div("Feature Importance", className="chart-title"),
                      dcc.Graph(figure=fig2, config={"displayModeBar":False})],
                     className="chart-panel full-width"),
        ]),
    ])


# ── RF CALLBACK ───────────────────────────────────────────────
@callback(Output("rf-content","children"), Input("rf-init","n_intervals"))
def rf_content(_):
    df = load_vietnam().copy()
    col = "new_cases_smoothed" if "new_cases_smoothed" in df.columns else "new_cases"
    q = df[col].quantile([0.33, 0.66, 0.90])
    def label(x):
        if x <= q[0.33]: return "Thấp"
        elif x <= q[0.66]: return "Trung bình"
        elif x <= q[0.90]: return "Cao"
        return "Rất cao"
    df["level"]      = df[col].apply(label)
    df["level_pred"] = df["level"].shift(-1).fillna("Thấp")  # Naive baseline nếu không có model

    model = load_model_safe("rf_classifier.pkl")
    status_text = "⚠ Model chưa train. Đang hiển thị phân bố thực tế." if not model else "✓ RF Classifier đã load."
    status_cls  = "status-warn" if not model else "status-ok"

    order = ["Thấp","Trung bình","Cao","Rất cao"]
    colors_lvl = {
        "Thấp":       COLORS["accent4"],
        "Trung bình": COLORS["accent3"],
        "Cao":        COLORS["accent"],
        "Rất cao":    COLORS["accent2"],
    }

    # Timeline với màu mức độ
    fig1 = go.Figure()
    for lvl in order:
        sub = df[df["level"]==lvl]
        fig1.add_trace(go.Scatter(
            x=sub["date"], y=sub[col], mode="markers",
            name=lvl, marker=dict(color=colors_lvl[lvl], size=3, opacity=0.7),
        ))
    fig1.update_layout(**PLOTLY_LAYOUT, height=300,
                       title="Phân Loại Mức Độ Dịch Theo Thời Gian", hovermode="x unified")

    # Distribution donut per level
    counts = df["level"].value_counts()
    fig2 = go.Figure(go.Pie(
        labels=counts.index, values=counts.values, hole=0.6,
        marker_colors=[colors_lvl.get(l, COLORS["accent"]) for l in counts.index],
        textinfo="label+percent",
    ))
    fig2.update_layout(**PLOTLY_LAYOUT, height=300, title="Phân Bố Mức Độ Dịch")

    return html.Div([
        html.Div(status_text, className=status_cls),
        html.Div([
            html.Div([html.Div("Timeline Phân Loại", className="chart-title"),
                      dcc.Graph(figure=fig1, config={"displayModeBar":False})],
                     className="chart-panel col-7"),
            html.Div([html.Div("Phân Bố", className="chart-title"),
                      dcc.Graph(figure=fig2, config={"displayModeBar":False})],
                     className="chart-panel col-5"),
        ], className="charts-row"),
    ])