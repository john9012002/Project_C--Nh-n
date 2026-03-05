"""
=============================================================
  Script Crawl Dữ Liệu Covid-19 - Our World in Data (OWID)
  Tác giả: Tạo bằng Claude AI
  Cách dùng: python3 crawl_covid19.py
  Yêu cầu: pip install pandas requests
=============================================================
"""

import pandas as pd
import requests
import io
import os
from datetime import datetime

OUTPUT_DIR = "./covid19_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("  COVID-19 DATA CRAWLER - Our World in Data")
print("=" * 60)

# ── 1. TẢI DỮ LIỆU TOÀN CẦU ──────────────────────────────────
print("\n[1/4] Đang tải dữ liệu từ Our World in Data...")
URL = "https://covid.ourworldindata.org/data/owid-covid-data.csv"

try:
    response = requests.get(URL, timeout=120)
    response.raise_for_status()
    print(f"      ✓ Tải thành công! ({len(response.content)/1024/1024:.1f} MB)")
except Exception as e:
    print(f"      ✗ Lỗi: {e}")
    print("      → Thử tải từ GitHub mirror...")
    URL_MIRROR = "https://raw.githubusercontent.com/owid/covid-19-data/master/public/data/owid-covid-data.csv"
    response = requests.get(URL_MIRROR, timeout=180)
    response.raise_for_status()
    print(f"      ✓ Tải từ mirror thành công!")

df = pd.read_csv(io.StringIO(response.text), low_memory=False)
df["date"] = pd.to_datetime(df["date"])

print(f"      ✓ Tổng số dòng    : {len(df):,}")
print(f"      ✓ Thời gian       : {df['date'].min().date()} → {df['date'].max().date()}")
print(f"      ✓ Số quốc gia     : {df['location'].nunique()}")
print(f"      ✓ Số cột dữ liệu  : {len(df.columns)}")

# ── 2. LOẠI BỎ AGGREGATE (Châu lục, Nhóm thu nhập...) ────────
EXCLUDE = [
    "World", "High income", "Upper middle income",
    "Lower middle income", "Low income",
    "Asia", "Europe", "Africa", "North America",
    "South America", "Oceania", "European Union",
    "Asia excl. China",
]
df_countries = df[~df["location"].isin(EXCLUDE)].copy()

# ── 3. CHỌN CỘT ───────────────────────────────────────────────
BASE_COLS    = ["iso_code", "continent", "location", "date", "population"]

CASES_COLS   = BASE_COLS + [
    "total_cases", "new_cases", "new_cases_smoothed",
    "total_cases_per_million", "new_cases_per_million", "new_cases_smoothed_per_million",
    "total_deaths", "new_deaths", "new_deaths_smoothed",
    "total_deaths_per_million", "new_deaths_per_million", "new_deaths_smoothed_per_million",
    "reproduction_rate",
    "hosp_patients", "hosp_patients_per_million",
    "icu_patients", "icu_patients_per_million",
    "weekly_hosp_admissions", "weekly_icu_admissions",
    "excess_mortality", "excess_mortality_cumulative",
    "excess_mortality_cumulative_per_million",
]

VAX_COLS     = BASE_COLS + [
    "total_vaccinations", "people_vaccinated", "people_fully_vaccinated",
    "total_boosters", "new_vaccinations", "new_vaccinations_smoothed",
    "total_vaccinations_per_hundred", "people_vaccinated_per_hundred",
    "people_fully_vaccinated_per_hundred", "total_boosters_per_hundred",
    "new_vaccinations_smoothed_per_million",
]

COUNTRY_META = BASE_COLS + [
    "population_density", "median_age", "aged_65_older", "aged_70_older",
    "gdp_per_capita", "extreme_poverty", "cardiovasc_death_rate",
    "diabetes_prevalence", "female_smokers", "male_smokers",
    "handwashing_facilities", "hospital_beds_per_thousand",
    "life_expectancy", "human_development_index",
]

def safe_select(df, cols):
    """Lấy các cột tồn tại trong dataframe"""
    return [c for c in cols if c in df.columns]

# ── 4. XUẤT DỮ LIỆU TOÀN CẦU ────────────────────────────────
print("\n[2/4] Đang xuất dữ liệu toàn cầu...")

# File 1: Ca nhiễm / Tử vong theo thời gian
df_cases = df_countries[safe_select(df_countries, CASES_COLS)].sort_values(["location", "date"])
path1 = f"{OUTPUT_DIR}/global_cases_deaths_timeseries.csv"
df_cases.to_csv(path1, index=False, encoding="utf-8-sig")
print(f"      ✓ {path1}")
print(f"        {len(df_cases):,} dòng | {df_cases['location'].nunique()} quốc gia")

# File 2: Vaccine theo thời gian
df_vax = df_countries[safe_select(df_countries, VAX_COLS)].sort_values(["location", "date"])
path2 = f"{OUTPUT_DIR}/global_vaccination_timeseries.csv"
df_vax.to_csv(path2, index=False, encoding="utf-8-sig")
print(f"      ✓ {path2}")
print(f"        {len(df_vax):,} dòng | {df_vax['location'].nunique()} quốc gia")

# File 3: Snapshot mới nhất mỗi quốc gia
df_latest = (
    df_countries
    .sort_values("date")
    .groupby("location", as_index=False)
    .last()
    [safe_select(df_countries, CASES_COLS + VAX_COLS + COUNTRY_META)]
)
# Loại bỏ cột trùng lặp
df_latest = df_latest.loc[:, ~df_latest.columns.duplicated()]
path3 = f"{OUTPUT_DIR}/global_latest_by_country.csv"
df_latest.to_csv(path3, index=False, encoding="utf-8-sig")
print(f"      ✓ {path3}")
print(f"        Snapshot mới nhất: {len(df_latest)} quốc gia | {len(df_latest.columns)} cột")

# ── 5. DỮ LIỆU VIỆT NAM ──────────────────────────────────────
print("\n[3/4] Đang trích xuất dữ liệu Việt Nam...")
df_vn = df[df["location"] == "Vietnam"].copy().sort_values("date").reset_index(drop=True)

# Lấy tất cả cột có ít nhất 1 giá trị
nonempty_cols = [c for c in df_vn.columns if df_vn[c].notna().sum() > 0]
df_vn_clean = df_vn[nonempty_cols]

path4 = f"{OUTPUT_DIR}/vietnam_full_timeseries.csv"
df_vn_clean.to_csv(path4, index=False, encoding="utf-8-sig")
print(f"      ✓ {path4}")
print(f"        {len(df_vn_clean):,} ngày | {len(df_vn_clean.columns)} cột có dữ liệu")

# In số liệu tóm tắt Việt Nam
latest_vn = df_vn.sort_values("date").iloc[-1]
print(f"\n      📊 Số liệu Việt Nam tính đến {latest_vn['date'].date()}:")
vn_stats = {
    "Tổng ca nhiễm":         "total_cases",
    "Tổng tử vong":          "total_deaths",
    "Tỷ lệ tử vong/nhiễm":   None,   # tính thủ công
    "Tổng mũi vaccine":      "total_vaccinations",
    "Người tiêm đủ liều":    "people_fully_vaccinated",
}
tc = latest_vn.get("total_cases", 0)
td = latest_vn.get("total_deaths", 0)
tv = latest_vn.get("total_vaccinations", float("nan"))
pf = latest_vn.get("people_fully_vaccinated", float("nan"))

for label, val in [
    ("Tổng ca nhiễm", tc), ("Tổng tử vong", td),
    ("Tổng mũi vaccine", tv), ("Người tiêm đủ liều", pf),
]:
    if pd.notna(val) and val:
        print(f"         {label:25s}: {int(val):>15,}")
if tc and td:
    print(f"         {'Tỷ lệ tử vong':25s}: {td/tc*100:>14.2f}%")

# ── 6. THỐNG KÊ ĐÔNG NAM Á (bonus) ───────────────────────────
print("\n[4/4] Đang tạo dữ liệu khu vực Đông Nam Á...")
SEA = ["Vietnam", "Thailand", "Indonesia", "Philippines", "Malaysia",
       "Singapore", "Myanmar", "Cambodia", "Laos", "Brunei", "Timor"]
df_sea = df[df["location"].isin(SEA)].copy()
# Loại bỏ cột trùng lặp khi kết hợp CASES_COLS + VAX_COLS
sea_cols = list(dict.fromkeys(CASES_COLS + VAX_COLS))  # giữ thứ tự, bỏ trùng
df_sea_cases = df_sea[safe_select(df_sea, sea_cols)].sort_values(["location","date"])
path5 = f"{OUTPUT_DIR}/southeast_asia_timeseries.csv"
df_sea_cases.to_csv(path5, index=False, encoding="utf-8-sig")
print(f"      ✓ {path5}")
print(f"        {len(df_sea_cases):,} dòng | {df_sea_cases['location'].nunique()} quốc gia ĐNA")

# ── 7. README ─────────────────────────────────────────────────
readme = f"""# Dữ liệu Covid-19 - Our World in Data
Crawl ngày: {datetime.now().strftime("%Y-%m-%d %H:%M")}
Nguồn: https://ourworldindata.org/coronavirus
GitHub: https://github.com/owid/covid-19-data

## Danh sách file

| File | Mô tả | Phạm vi |
|------|-------|---------|
| global_cases_deaths_timeseries.csv | Ca nhiễm, tử vong, bệnh viện theo ngày | Toàn cầu |
| global_vaccination_timeseries.csv  | Tiêm chủng vaccine theo ngày | Toàn cầu |
| global_latest_by_country.csv       | Snapshot mới nhất mỗi quốc gia | Toàn cầu |
| vietnam_full_timeseries.csv        | Toàn bộ chỉ số Việt Nam theo ngày | Việt Nam |
| southeast_asia_timeseries.csv      | Dữ liệu 11 nước Đông Nam Á | ĐNA |

## Mô tả cột chính

### Ca nhiễm & Tử vong
| Cột | Ý nghĩa |
|-----|---------|
| total_cases | Tổng ca nhiễm tích lũy |
| new_cases | Ca nhiễm mới trong ngày |
| new_cases_smoothed | Ca nhiễm mới (TB 7 ngày) |
| total_deaths | Tổng tử vong tích lũy |
| new_deaths | Tử vong mới trong ngày |
| *_per_million | Chỉ số trên 1 triệu dân |
| reproduction_rate | Hệ số lây R |
| hosp_patients | Bệnh nhân đang nằm viện |
| icu_patients | Bệnh nhân ICU |
| excess_mortality | Tỷ lệ tử vong vượt mức bình thường |

### Vaccine
| Cột | Ý nghĩa |
|-----|---------|
| total_vaccinations | Tổng số mũi tiêm |
| people_vaccinated | Số người đã tiêm ≥1 mũi |
| people_fully_vaccinated | Số người tiêm đủ liều |
| total_boosters | Tổng mũi nhắc lại (booster) |
| *_per_hundred | Chỉ số trên 100 dân |

### Metadata quốc gia
| Cột | Ý nghĩa |
|-----|---------|
| gdp_per_capita | GDP bình quân đầu người (USD) |
| median_age | Tuổi trung vị |
| human_development_index | Chỉ số HDI |
| hospital_beds_per_thousand | Giường bệnh / 1000 dân |

## Gợi ý phân tích cho bài tập
1. **Time Series Analysis**: Xu hướng ca nhiễm/tử vong theo làn sóng dịch
2. **Correlation Analysis**: Tương quan tỷ lệ vaccine vs tỷ lệ tử vong
3. **Country Comparison**: So sánh các chỉ số giữa Việt Nam và khu vực ĐNA
4. **Regression**: Dự đoán ca nhiễm dựa trên R-number và mật độ dân số
5. **Clustering**: Phân nhóm quốc gia theo đặc điểm dịch bệnh
6. **Heatmap**: Tử vong vượt mức (excess mortality) theo quốc gia và tháng
"""
with open(f"{OUTPUT_DIR}/README.md", "w", encoding="utf-8") as f:
    f.write(readme)

print(f"\n{'='*60}")
print(f"  ✅ HOÀN THÀNH! Dữ liệu lưu tại: ./{OUTPUT_DIR}/")
print(f"  📁 5 file CSV + 1 README.md")
print(f"{'='*60}")