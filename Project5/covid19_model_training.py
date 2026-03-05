"""
=============================================================
  COVID-19 - FULL ML TRAINING PIPELINE
  Models:
    1. LSTM          → Dự đoán ca nhiễm (Time Series)
    2. XGBoost       → Dự đoán tử vong  (Regression)
    3. Random Forest → Phân loại mức độ dịch (Classification)
    4. K-Means       → Phân nhóm quốc gia (Clustering)

  Cách dùng:
    pip install pandas numpy scikit-learn xgboost lightgbm tensorflow matplotlib seaborn joblib
    python covid19_model_training.py

  Dữ liệu cần có (từ crawl_covid19.py):
    ./covid19_data/vietnam_full_timeseries.csv
    ./covid19_data/global_latest_by_country.csv
    ./covid19_data/global_cases_deaths_timeseries.csv
=============================================================
"""

import os, warnings, joblib
warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import keras
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    classification_report, confusion_matrix, silhouette_score
)
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# ── CẤU HÌNH ──────────────────────────────────────────────────
DATA_DIR   = "./covid19_data"
OUTPUT_DIR = "./model_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/models",  exist_ok=True)
os.makedirs(f"{OUTPUT_DIR}/figures", exist_ok=True)

SEED       = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

SEQ_LEN    = 30      # Số ngày nhìn lại cho LSTM
FORECAST   = 7       # Dự đoán trước N ngày
EPOCHS     = 50
BATCH_SIZE = 32

print("=" * 65)
print("  COVID-19 FULL ML TRAINING PIPELINE")
print("=" * 65)

# ═══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ═══════════════════════════════════════════════════════════════

def print_section(title):
    print(f"\n{'─'*65}")
    print(f"  {title}")
    print(f"{'─'*65}")

def save_figure(name):
    path = f"{OUTPUT_DIR}/figures/{name}.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"      📊 Biểu đồ: {path}")

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def make_sequences(data, seq_len, forecast=1):
    """Tạo chuỗi (X, y) cho LSTM"""
    X, y = [], []
    for i in range(len(data) - seq_len - forecast + 1):
        X.append(data[i : i + seq_len])
        y.append(data[i + seq_len : i + seq_len + forecast])
    return np.array(X), np.array(y)

# ═══════════════════════════════════════════════════════════════
# LOAD DỮ LIỆU
# ═══════════════════════════════════════════════════════════════
print_section("0. LOAD DỮ LIỆU")

# Việt Nam
vn_path = f"{DATA_DIR}/vietnam_full_timeseries.csv"
if not os.path.exists(vn_path):
    raise FileNotFoundError(f"Không tìm thấy: {vn_path}\nHãy chạy crawl_covid19.py trước!")

df_vn = pd.read_csv(vn_path, parse_dates=["date"]).sort_values("date").reset_index(drop=True)
print(f"  ✓ Vietnam  : {len(df_vn):,} ngày  ({df_vn['date'].min().date()} → {df_vn['date'].max().date()})")

# Toàn cầu - latest snapshot
gl_path = f"{DATA_DIR}/global_latest_by_country.csv"
df_global = pd.read_csv(gl_path) if os.path.exists(gl_path) else None
if df_global is not None:
    print(f"  ✓ Global   : {len(df_global)} quốc gia (snapshot)")

# Toàn cầu - time series
ts_path = f"{DATA_DIR}/global_cases_deaths_timeseries.csv"
df_ts = pd.read_csv(ts_path, parse_dates=["date"]) if os.path.exists(ts_path) else None
if df_ts is not None:
    print(f"  ✓ Timeseries: {len(df_ts):,} dòng | {df_ts['location'].nunique()} quốc gia")

# ═══════════════════════════════════════════════════════════════
# MODEL 1 — LSTM: DỰ ĐOÁN CA NHIỄM (TIME SERIES)
# ═══════════════════════════════════════════════════════════════
print_section("MODEL 1 — LSTM: Dự đoán ca nhiễm")

# 1.1 Chuẩn bị dữ liệu
col_cases = "new_cases_smoothed" if "new_cases_smoothed" in df_vn.columns else "new_cases"
series = df_vn[col_cases].fillna(0).values.reshape(-1, 1)

scaler_lstm = MinMaxScaler()
series_scaled = scaler_lstm.fit_transform(series)

X_lstm, y_lstm = make_sequences(series_scaled, SEQ_LEN, FORECAST)
print(f"  Dữ liệu : {len(series)} ngày → {len(X_lstm)} mẫu  (seq={SEQ_LEN}, forecast={FORECAST})")

# Train/Test split (80/20, không shuffle vì time series)
split = int(len(X_lstm) * 0.8)
X_tr, X_te = X_lstm[:split], X_lstm[split:]
y_tr, y_te = y_lstm[:split], y_lstm[split:]

# 1.2 Xây dựng model
model_lstm = Sequential([
    Input(shape=(SEQ_LEN, 1)),
    LSTM(64, return_sequences=True),
    Dropout(0.2),
    LSTM(32, return_sequences=False),
    Dropout(0.2),
    Dense(FORECAST),
])
model_lstm.compile(optimizer="adam", loss="mse", metrics=["mae"])
model_lstm.summary()

# 1.3 Training
es = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
history = model_lstm.fit(
    X_tr, y_tr,
    validation_split=0.1,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    callbacks=[es],
    verbose=1,
)
print(f"\n  ✓ Trained {len(history.history['loss'])} epochs")

# 1.4 Đánh giá
y_pred_scaled = model_lstm.predict(X_te, verbose=0)
y_pred = scaler_lstm.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
y_true = scaler_lstm.inverse_transform(y_te.reshape(-1, 1)).flatten()

mae_lstm  = mean_absolute_error(y_true, y_pred)
rmse_lstm = rmse(y_true, y_pred)
r2_lstm   = r2_score(y_true, y_pred)
print(f"\n  📈 Kết quả LSTM:")
print(f"     MAE  = {mae_lstm:,.1f} ca/ngày")
print(f"     RMSE = {rmse_lstm:,.1f} ca/ngày")
print(f"     R²   = {r2_lstm:.4f}")

# 1.5 Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(history.history["loss"],     label="Train Loss")
axes[0].plot(history.history["val_loss"], label="Val Loss")
axes[0].set_title("LSTM - Learning Curve"); axes[0].legend(); axes[0].grid(True)
n_plot = min(200, len(y_true))
axes[1].plot(y_true[-n_plot:], label="Thực tế", alpha=0.8)
axes[1].plot(y_pred[-n_plot:], label="Dự đoán", alpha=0.8, linestyle="--")
axes[1].set_title(f"LSTM - Dự đoán vs Thực tế (R²={r2_lstm:.3f})")
axes[1].legend(); axes[1].grid(True)
plt.tight_layout()
save_figure("01_lstm_results")

# 1.6 Lưu model
model_lstm.save(f"{OUTPUT_DIR}/models/lstm_cases.keras")
joblib.dump(scaler_lstm, f"{OUTPUT_DIR}/models/scaler_lstm.pkl")
print(f"  ✓ Model lưu: {OUTPUT_DIR}/models/lstm_cases.keras")

# ═══════════════════════════════════════════════════════════════
# MODEL 2 — XGBOOST: DỰ ĐOÁN TỬ VONG (REGRESSION)
# ═══════════════════════════════════════════════════════════════
print_section("MODEL 2 — XGBoost: Dự đoán tử vong")

# 2.1 Feature engineering
df_xgb = df_vn.copy()
df_xgb["date_ordinal"] = df_xgb["date"].map(pd.Timestamp.toordinal)

# Lag features
for lag in [1, 3, 7, 14]:
    df_xgb[f"cases_lag{lag}"]  = df_xgb["new_cases"].shift(lag)
    df_xgb[f"deaths_lag{lag}"] = df_xgb["new_deaths"].shift(lag)

# Rolling features
for win in [7, 14, 30]:
    df_xgb[f"cases_roll{win}_mean"] = df_xgb["new_cases"].rolling(win).mean()
    df_xgb[f"cases_roll{win}_std"]  = df_xgb["new_cases"].rolling(win).std()
    df_xgb[f"deaths_roll{win}_mean"]= df_xgb["new_deaths"].rolling(win).mean()

# Time features
df_xgb["day_of_week"] = df_xgb["date"].dt.dayofweek
df_xgb["month"]       = df_xgb["date"].dt.month
df_xgb["week"]        = df_xgb["date"].dt.isocalendar().week.astype(int)

# Vaccine features (nếu có)
if "people_fully_vaccinated_per_hundred" in df_xgb.columns:
    df_xgb["vax_rate"] = df_xgb["people_fully_vaccinated_per_hundred"].fillna(0)

# Chỉ lấy cột numeric, loại bỏ cột text và cột target
EXCLUDE_XGB = {"date", "location", "new_deaths", "new_deaths_smoothed",
               "total_deaths", "total_deaths_per_million", "iso_code", "continent"}
FEATURES_XGB = [c for c in df_xgb.select_dtypes(include="number").columns
                if c not in EXCLUDE_XGB]
TARGET_XGB = "new_deaths"

df_xgb_clean = df_xgb[FEATURES_XGB + [TARGET_XGB]].dropna(subset=[TARGET_XGB])
X = df_xgb_clean[FEATURES_XGB]
y = df_xgb_clean[TARGET_XGB].clip(lower=0)

# Impute remaining NaN
imp = SimpleImputer(strategy="median")
X_imp = imp.fit_transform(X)

X_tr, X_te, y_tr, y_te = train_test_split(X_imp, y, test_size=0.2, random_state=SEED, shuffle=False)
print(f"  Dữ liệu : {len(df_xgb_clean)} mẫu  |  {len(FEATURES_XGB)} features")
print(f"  Train/Test: {len(X_tr)} / {len(X_te)}")

# 2.2 Training
model_xgb = xgb.XGBRegressor(
    n_estimators    = 500,
    learning_rate   = 0.05,
    max_depth       = 6,
    subsample       = 0.8,
    colsample_bytree= 0.8,
    min_child_weight= 3,
    random_state    = SEED,
    early_stopping_rounds = 20,
    eval_metric     = "rmse",
    verbosity       = 0,
)
model_xgb.fit(X_tr, y_tr, eval_set=[(X_te, y_te)], verbose=False)

# 2.3 Đánh giá
y_pred = model_xgb.predict(X_te).clip(min=0)
mae_xgb  = mean_absolute_error(y_te, y_pred)
rmse_xgb = rmse(y_te, y_pred)
r2_xgb   = r2_score(y_te, y_pred)
print(f"\n  📈 Kết quả XGBoost:")
print(f"     MAE  = {mae_xgb:.2f} ca tử vong/ngày")
print(f"     RMSE = {rmse_xgb:.2f}")
print(f"     R²   = {r2_xgb:.4f}")

# 2.4 Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
axes[0].plot(y_te.values, label="Thực tế", alpha=0.8)
axes[0].plot(y_pred,      label="Dự đoán", alpha=0.8, linestyle="--")
axes[0].set_title(f"XGBoost - Dự đoán tử vong (R²={r2_xgb:.3f})")
axes[0].legend(); axes[0].grid(True)

feat_imp = pd.Series(model_xgb.feature_importances_, index=FEATURES_XGB).nlargest(15)
feat_imp.sort_values().plot(kind="barh", ax=axes[1], color="steelblue")
axes[1].set_title("Top 15 Feature Importance"); axes[1].grid(axis="x")
plt.tight_layout()
save_figure("02_xgboost_results")

# 2.5 Lưu
joblib.dump(model_xgb, f"{OUTPUT_DIR}/models/xgboost_deaths.pkl")
joblib.dump(imp,       f"{OUTPUT_DIR}/models/xgb_imputer.pkl")
print(f"  ✓ Model lưu: {OUTPUT_DIR}/models/xgboost_deaths.pkl")

# ═══════════════════════════════════════════════════════════════
# MODEL 3 — RANDOM FOREST: PHÂN LOẠI MỨC ĐỘ DỊCH (CLASSIFICATION)
# ═══════════════════════════════════════════════════════════════
print_section("MODEL 3 — Random Forest: Phân loại mức độ dịch")

# 3.1 Tạo nhãn mức độ dịch
df_clf = df_vn.copy()
cases_col = "new_cases_smoothed" if "new_cases_smoothed" in df_clf.columns else "new_cases"

q1, q2, q3 = df_clf[cases_col].quantile([0.33, 0.66, 0.90])
def assign_level(x):
    if x <= q1: return 0   # Thấp (Xanh)
    elif x <= q2: return 1 # Trung bình (Vàng)
    elif x <= q3: return 2 # Cao (Cam)
    else: return 3         # Rất cao (Đỏ)

df_clf["outbreak_level"] = df_clf[cases_col].apply(assign_level)
label_map = {0: "Thấp", 1: "Trung bình", 2: "Cao", 3: "Rất cao"}
print(f"  Phân bố nhãn:")
for k, v in label_map.items():
    n = (df_clf["outbreak_level"] == k).sum()
    print(f"     Mức {k} ({v}): {n} ngày ({n/len(df_clf)*100:.1f}%)")

# 3.2 Feature engineering
for lag in [1, 3, 7]:
    df_clf[f"cases_lag{lag}"]  = df_clf["new_cases"].shift(lag)
    df_clf[f"deaths_lag{lag}"] = df_clf["new_deaths"].shift(lag)
for win in [7, 14]:
    df_clf[f"cases_ma{win}"]  = df_clf["new_cases"].rolling(win).mean()
    df_clf[f"deaths_ma{win}"] = df_clf["new_deaths"].rolling(win).mean()

df_clf["day_of_week"] = df_clf["date"].dt.dayofweek
df_clf["month"]       = df_clf["date"].dt.month
if "people_fully_vaccinated_per_hundred" in df_clf.columns:
    df_clf["vax_rate"] = df_clf["people_fully_vaccinated_per_hundred"].fillna(0)

EXCLUDE_CLF = {"date", "location", "outbreak_level", "iso_code", "continent",
               cases_col, "new_cases", "new_cases_smoothed"}
FEATURES_CLF = [c for c in df_clf.select_dtypes(include="number").columns
                if c not in EXCLUDE_CLF]
TARGET_CLF = "outbreak_level"

# Chỉ drop dòng thiếu TARGET, dùng imputer xử lý NaN trong features
df_clf_prep = df_clf[FEATURES_CLF + [TARGET_CLF]].dropna(subset=[TARGET_CLF]).copy()

# Loại bỏ các cột có >70% NaN (quá ít dữ liệu để impute)
thresh = int(len(df_clf_prep) * 0.3)
df_clf_prep = df_clf_prep.dropna(axis=1, thresh=thresh)
FEATURES_CLF = [c for c in df_clf_prep.columns if c != TARGET_CLF]

X = df_clf_prep[FEATURES_CLF]
y = df_clf_prep[TARGET_CLF]

imp_clf = SimpleImputer(strategy="median")
X_imp = imp_clf.fit_transform(X)

X_tr, X_te, y_tr, y_te = train_test_split(X_imp, y, test_size=0.2, random_state=SEED, shuffle=False)
print(f"\n  Dữ liệu : {len(df_clf_prep)} mẫu  |  {len(FEATURES_CLF)} features")

# 3.3 Training
model_rf = RandomForestClassifier(
    n_estimators = 200,
    max_depth    = 12,
    min_samples_split = 5,
    class_weight = "balanced",
    random_state = SEED,
    n_jobs       = -1,
)
model_rf.fit(X_tr, y_tr)

# 3.4 Đánh giá
y_pred = model_rf.predict(X_te)
print(f"\n  📈 Kết quả Random Forest:")
actual_labels = sorted(y_te.unique())
print(classification_report(
    y_te, y_pred,
    labels=actual_labels,
    target_names=[label_map[i] for i in actual_labels],
    zero_division=0
))

# 3.5 Confusion Matrix
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
cm = confusion_matrix(y_te, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=axes[0],
            xticklabels=[label_map[i] for i in actual_labels],
            yticklabels=[label_map[i] for i in actual_labels])
axes[0].set_title("Confusion Matrix - Mức độ dịch")
axes[0].set_xlabel("Dự đoán"); axes[0].set_ylabel("Thực tế")

feat_imp_rf = pd.Series(model_rf.feature_importances_, index=FEATURES_CLF).nlargest(15)
feat_imp_rf.sort_values().plot(kind="barh", ax=axes[1], color="darkorange")
axes[1].set_title("Top 15 Feature Importance - RF"); axes[1].grid(axis="x")
plt.tight_layout()
save_figure("03_random_forest_results")

joblib.dump(model_rf,  f"{OUTPUT_DIR}/models/rf_classifier.pkl")
joblib.dump(imp_clf,   f"{OUTPUT_DIR}/models/rf_imputer.pkl")
print(f"  ✓ Model lưu: {OUTPUT_DIR}/models/rf_classifier.pkl")

# ═══════════════════════════════════════════════════════════════
# MODEL 4 — K-MEANS: PHÂN NHÓM QUỐC GIA (CLUSTERING)
# ═══════════════════════════════════════════════════════════════
print_section("MODEL 4 — K-Means: Phân nhóm quốc gia")

# 4.1 Chuẩn bị (dùng global snapshot)
if df_global is None:
    print("  ⚠ Không tìm thấy global_latest_by_country.csv, bỏ qua bước này.")
else:
    CLUSTER_FEATURES = [
        "total_cases_per_million", "total_deaths_per_million",
        "people_fully_vaccinated_per_hundred",
        "gdp_per_capita", "median_age", "human_development_index",
        "hospital_beds_per_thousand", "aged_65_older",
    ]
    feat_exist = [f for f in CLUSTER_FEATURES if f in df_global.columns]
    df_cl = df_global[["location"] + feat_exist].dropna(thresh=len(feat_exist)-2)
    df_cl = df_cl.dropna(subset=["total_cases_per_million", "total_deaths_per_million"])

    imp_cl = SimpleImputer(strategy="median")
    X_raw  = imp_cl.fit_transform(df_cl[feat_exist])

    scaler_cl = StandardScaler()
    X_scaled  = scaler_cl.fit_transform(X_raw)
    print(f"  Dữ liệu : {len(df_cl)} quốc gia  |  {len(feat_exist)} features")

    # 4.2 Elbow method chọn K
    inertias, sils = [], []
    K_range = range(2, 9)
    for k in K_range:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, km.labels_))

    best_k = K_range[np.argmax(sils)]
    print(f"  Silhouette scores: {[f'{s:.3f}' for s in sils]}")
    print(f"  → K tối ưu (Silhouette): {best_k}")

    # 4.3 Train với K tối ưu
    model_km = KMeans(n_clusters=best_k, random_state=SEED, n_init=20)
    df_cl["cluster"] = model_km.fit_predict(X_scaled)

    print(f"\n  📈 Phân bố cluster:")
    for c in sorted(df_cl["cluster"].unique()):
        countries = df_cl[df_cl["cluster"] == c]["location"].tolist()
        print(f"     Cluster {c} ({len(countries)} quốc gia): {', '.join(countries[:6])}{'...' if len(countries)>6 else ''}")

    vn_cluster = df_cl[df_cl["location"] == "Vietnam"]["cluster"].values
    if len(vn_cluster):
        print(f"\n  🇻🇳 Việt Nam thuộc Cluster {vn_cluster[0]}")

    sil_final = silhouette_score(X_scaled, df_cl["cluster"])
    print(f"  Silhouette Score (K={best_k}): {sil_final:.4f}")

    # 4.4 PCA visualization
    pca = PCA(n_components=2, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))

    palette = sns.color_palette("Set2", best_k)
    for c in range(best_k):
        mask = df_cl["cluster"] == c
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1],
                        label=f"Cluster {c}", s=60, alpha=0.75, color=palette[c])
        for _, row in df_cl[mask & df_cl["location"].isin(
            ["Vietnam","United States","China","India","Germany","Brazil","Singapore"])
        ].iterrows():
            idx = df_cl.index.get_loc(_)
            axes[0].annotate(row["location"], (X_pca[idx, 0], X_pca[idx, 1]),
                             fontsize=7, ha="left")
    axes[0].set_title(f"K-Means Clustering (K={best_k}) - PCA 2D")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    # Elbow + Silhouette
    ax2 = axes[1]
    ax3 = ax2.twinx()
    ax2.plot(list(K_range), inertias, "bo-", label="Inertia (Elbow)")
    ax3.plot(list(K_range), sils,     "rs--", label="Silhouette")
    ax2.axvline(best_k, color="gray", linestyle=":", alpha=0.6)
    ax2.set_xlabel("Số cluster K"); ax2.set_ylabel("Inertia", color="blue")
    ax3.set_ylabel("Silhouette Score", color="red")
    ax2.set_title("Elbow Method & Silhouette Score")
    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax3.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    save_figure("04_kmeans_results")

    # Radar chart - đặc trưng mỗi cluster
    cluster_profile = df_cl.groupby("cluster")[feat_exist].mean()
    cluster_norm    = (cluster_profile - cluster_profile.min()) / (cluster_profile.max() - cluster_profile.min() + 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(feat_exist), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    for c in range(best_k):
        vals = cluster_norm.loc[c].tolist() + [cluster_norm.loc[c].tolist()[0]]
        ax.plot(angles, vals, "o-", linewidth=2, label=f"Cluster {c}", color=palette[c])
        ax.fill(angles, vals, alpha=0.1, color=palette[c])
    ax.set_xticks(angles[:-1])
    tick_labels = [f.replace("_", "\n").replace("per\nmillion","/ triệu").replace("per\nhundred","/ 100")
                   for f in feat_exist]
    ax.set_xticklabels(tick_labels, size=8)
    ax.set_title("Đặc trưng trung bình mỗi Cluster", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    save_figure("04b_cluster_radar")

    # Xuất CSV kết quả cluster
    df_cl.to_csv(f"{OUTPUT_DIR}/cluster_results.csv", index=False, encoding="utf-8-sig")
    joblib.dump(model_km,   f"{OUTPUT_DIR}/models/kmeans.pkl")
    joblib.dump(scaler_cl,  f"{OUTPUT_DIR}/models/scaler_cluster.pkl")
    joblib.dump(imp_cl,     f"{OUTPUT_DIR}/models/imputer_cluster.pkl")
    print(f"  ✓ Model lưu: {OUTPUT_DIR}/models/kmeans.pkl")
    print(f"  ✓ Kết quả : {OUTPUT_DIR}/cluster_results.csv")

# ═══════════════════════════════════════════════════════════════
# TỔNG KẾT
# ═══════════════════════════════════════════════════════════════
print_section("TỔNG KẾT")
print(f"""
  ┌─────────────────────────────────────────────────────────┐
  │  Model                │ Metric                          │
  ├─────────────────────────────────────────────────────────┤
  │  LSTM (ca nhiễm)      │ MAE={mae_lstm:>10,.1f}  R²={r2_lstm:.4f}     │
  │  XGBoost (tử vong)    │ MAE={mae_xgb:>10.2f}  R²={r2_xgb:.4f}     │
  │  RandomForest (level) │ Xem classification_report       │
  │  K-Means (cluster)    │ Silhouette={sil_final:.4f}               │
  └─────────────────────────────────────────────────────────┘
""")
print(f"  📁 Models   : {OUTPUT_DIR}/models/")
print(f"  📊 Biểu đồ  : {OUTPUT_DIR}/figures/")
print(f"  📄 Kết quả  : {OUTPUT_DIR}/cluster_results.csv")
print(f"\n{'='*65}")
print(f"  ✅ HOÀN THÀNH!")
print(f"{'='*65}")