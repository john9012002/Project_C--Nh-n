"""
VietNews Insight - He thong phan tich xu huong thi truong tu bao chi chinh thong
=================================================================================
Thu thap & phan tich du lieu tu VnExpress va VietnamNet
"""

import os
import sys
import json
import random
import datetime
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

# =====================================================================
# 1. CAU HINH
# =====================================================================
BASE_DIR   = Path(__file__).parent.resolve()
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"

for _d in (DATA_DIR, OUTPUT_DIR):
    _d.mkdir(exist_ok=True)

# -- Nguon bao --------------------------------------------------------
SOURCES = {
    "VnExpress": {
        "kinh_doanh":  "https://vnexpress.net/kinh-doanh",
        "chung_khoan": "https://vnexpress.net/kinh-doanh/chung-khoan",
    },
    "VietnamNet": {
        "kinh_doanh":  "https://vietnamnet.vn/kinh-doanh",
        "chung_khoan": "https://vietnamnet.vn/kinh-doanh/chung-khoan",
    },
}

STOPWORDS = {
    "va", "cua", "trong", "la", "co", "cac", "voi", "de", "cho", "tu",
    "nay", "da", "duoc", "khong", "mot", "ve", "theo", "tren", "khi",
    "den", "tai", "hay", "se", "nhu", "bi", "sau", "do", "vao", "ra",
    "thi", "ma", "cung", "dang", "nhung", "lai", "nen", "rang", "vi",
    "qua", "con", "hon", "len", "xuong", "chi", "toi", "day", "ho",
    "ta", "ong", "ba", "o", "van", "the", "viet", "nam",
    "and", "the", "for", "this", "that", "with", "are", "was",
}

KEYWORDS = [
    "Lai suat", "Vang", "Bat dong san", "Chung khoan",
    "VN-Index", "Ty gia", "USD", "Ngan hang", "Lam phat",
    "Xuat khau", "FDI", "Trai phieu", "Crypto", "Bitcoin",
    "GDP", "Co phieu", "Dau", "Thep", "Det may", "IPO",
]

# =====================================================================
# 2. LOGGING
# =====================================================================

# =====================================================================
# 3. SCRAPER
# =====================================================================
def scrape_vnexpress(url: str, category: str) -> list:
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        out  = []
        for item in soup.select("article.item-news")[:20]:
            t = item.select_one("h3.title-news a, h2.title-news a")
            d = item.select_one("p.description a, p.description")
            if t:
                out.append({"source": "VnExpress", "category": category,
                            "title": t.get_text(strip=True),
                            "sapo":  d.get_text(strip=True) if d else "",
                            "date":  datetime.date.today().isoformat()})
        return out
    except Exception as e:
        print("[WARN]", f"VnExpress scrape loi: {e}")
        return []


def scrape_vietnamnet(url: str, category: str) -> list:
    try:
        import requests
        from bs4 import BeautifulSoup
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
        soup = BeautifulSoup(resp.text, "html.parser")
        out  = []
        for item in soup.select("div.verticalPost__main, article.featured-story")[:20]:
            t = item.select_one("h3 a, h2 a")
            d = item.select_one("p.verticalPost__main-desc, p.desc")
            if t:
                out.append({"source": "VietnamNet", "category": category,
                            "title": t.get_text(strip=True),
                            "sapo":  d.get_text(strip=True) if d else "",
                            "date":  datetime.date.today().isoformat()})
        return out
    except Exception as e:
        print("[WARN]", f"VietnamNet scrape loi: {e}")
        return []

# =====================================================================
# 4. DU LIEU MAU
# =====================================================================
_HEADLINES = [
    ("Lai suat ngan hang giam manh nguoi vay huong loi", "VnExpress"),
    ("VN-Index tang 15 diem co phieu ngan hang dan dat thi truong", "VnExpress"),
    ("Gia vang SJC vuot 92 trieu dong moi luong ky luc moi", "VnExpress"),
    ("Bat dong san TP.HCM thanh khoan cai thien gia neo cao", "VnExpress"),
    ("Ty gia USD VND bien dong Ngan hang Nha nuoc can thiep", "VietnamNet"),
    ("Xuat khau det may 8 thang dat 28 ty USD", "VietnamNet"),
    ("FDI vao Viet Nam tang 15 phan tram tin hieu tich cuc", "VietnamNet"),
    ("Lam phat thang 8 tang 4.3 phan tram ap luc tu gia thuc pham", "VnExpress"),
    ("Trai phieu doanh nghiep thi truong dan hoi phuc sau khung hoang", "VnExpress"),
    ("Co phieu thep but pha HPG tang 5 phan tram trong phien sang", "VietnamNet"),
    ("Bitcoin vuot 70000 USD crypto Viet Nam soi dong tro lai", "VnExpress"),
    ("GDP quy III tang 6.82 phan tram kinh te Viet Nam giu da tang truong", "VietnamNet"),
    ("Dau tho giam gia chi phi san xuat toan cau ha nhiet", "VnExpress"),
    ("IPO loat cong ty lon quy IV thi truong chung khoan ky vong", "VietnamNet"),
    ("Ngan hang Nha nuoc giu lai suat dieu hanh tin dung tang cham", "VnExpress"),
    ("Vang the gioi len cao nhat 6 thang nha dau tu lo ngai suy thoai", "VietnamNet"),
    ("Bat dong san cong nghiep vung trang sang trong buc tranh am dam", "VnExpress"),
    ("Chung khoan phai sinh VN30 hut dong tien khoi luong ky luc", "VietnamNet"),
    ("USD tang dong noi te nhieu quoc gia Dong Nam A chiu ap luc", "VnExpress"),
    ("FDI Han Quoc dan dau von dang ky tai Viet Nam nam nay", "VietnamNet"),
    ("Lai suat huy dong tai nhieu nha bang xuong muc thap ky luc", "VnExpress"),
    ("Thi truong chung khoan tuan toi VN-Index huong den 1300 diem", "VietnamNet"),
    ("Xuat khau gao Viet Nam lap ky luc gia tri vuot 4 ty USD", "VnExpress"),
    ("Ngan hang so hut khach loi nhuan nganh tai chinh tang manh", "VietnamNet"),
    ("Co phieu bat dong san hoi phuc nha dau tu lac quan hon", "VnExpress"),
    ("Bitcoin va Ethereum giam manh sau quyet dinh lai suat Fed", "VietnamNet"),
    ("Lam phat toan cau ha dan ky vong cat giam lai suat tang cao", "VnExpress"),
    ("Trai phieu chinh phu ky han 10 nam duoc phat hanh thanh cong", "VietnamNet"),
    ("Gia dau Brent on dinh quanh 85 USD moi thung OPEC duy tri han ngach", "VnExpress"),
    ("IPO VPBank Securities thu hut su quan tam cua nha dau tu ngoai", "VietnamNet"),
]

_SAPO = [
    "Theo cac chuyen gia {kw} dang la tam diem chu y cua thi truong.",
    "Du lieu moi nhat cho thay {kw} co xu huong tich cuc trong thang nay.",
    "Nhieu nha dau tu dang dieu chinh danh muc sau bien dong cua {kw}.",
    "Cac yeu to vi mo tiep tuc tac dong den {kw} theo nhan dinh chuyen gia.",
    "Thi truong ghi nhan su quan tam dac biet den {kw} trong boi canh toan cau bat on.",
]


def generate_sample_data(days_back: int = 90) -> pd.DataFrame:
    records, rng = [], random.Random(42)
    today = datetime.date.today()
    for i in range(days_back):
        date = today - datetime.timedelta(days=i)
        for _ in range(rng.randint(8, 20)):
            h, src = rng.choice(_HEADLINES)
            kw     = rng.choice(KEYWORDS)
            records.append({
                "source":   src,
                "category": rng.choice(["kinh_doanh", "chung_khoan"]),
                "title":    h,
                "sapo":     rng.choice(_SAPO).format(kw=kw),
                "date":     date.isoformat(),
            })
    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df["date"])
    return df

# =====================================================================
# 5. THU THAP
# =====================================================================
def collect_daily():
    print("Bat dau thu thap du lieu...")
    articles = []
    for src, cats in SOURCES.items():
        for cat, url in cats.items():
            arts = scrape_vnexpress(url, cat) if src == "VnExpress" \
                   else scrape_vietnamnet(url, cat)
            articles.extend(arts)
            print(f"  {src}/{cat}: {len(arts)} bai")
    if articles:
        df   = pd.DataFrame(articles)
        path = DATA_DIR / f"articles_{datetime.date.today().isoformat()}.csv"
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print(f"  Luu {len(articles)} bai -> {path}")
    else:
        print("[WARN]", "  Khong scrape duoc (offline), se dung du lieu mau.")

# =====================================================================
# 6. PHAN TICH
# =====================================================================
def tokenize(text: str) -> list:
    words = re.findall(r'[a-zA-Z]+', text.lower())
    return [w for w in words if w not in STOPWORDS and len(w) > 2]


def count_keywords(df: pd.DataFrame, window_days: int = 7) -> Counter:
    cutoff   = df["date"].max() - pd.Timedelta(days=window_days)
    recent   = df[df["date"] >= cutoff]
    all_text = " ".join(recent["title"].fillna("").tolist() +
                        recent["sapo"].fillna("").tolist())
    counter  = Counter()
    tl       = all_text.lower()
    for kw in KEYWORDS:
        cnt = tl.count(kw.lower())
        if cnt:
            counter[kw] += cnt * 3
    for w in tokenize(all_text):
        counter[w] += 1
    for sw in STOPWORDS:
        counter.pop(sw, None)
    return counter


def keyword_monthly(df: pd.DataFrame, keyword: str) -> pd.Series:
    df       = df.copy()
    df["month"]  = df["date"].dt.to_period("M")
    text_col     = df["title"].fillna("") + " " + df["sapo"].fillna("")
    df["has_kw"] = text_col.str.lower().str.count(keyword.lower())
    return df.groupby("month")["has_kw"].sum().sort_index()

# =====================================================================
# 7. WORDCLOUD (matplotlib thuan)
# =====================================================================
_PALETTE = [
    "#E63946","#457B9D","#2D6A4F","#F4A261","#9B5DE5",
    "#00B4D8","#D62828","#06D6A0","#FB8500","#023E8A",
    "#7B2D8B","#C77DFF",
]


def draw_wordcloud_matplotlib(counter: Counter, ax, title: str):
    top = counter.most_common(40)
    if not top:
        ax.text(0.5, 0.5, "Khong co du lieu", ha="center", va="center", color="white")
        return
    words, freqs = zip(*top)
    max_f, min_f = max(freqs), min(freqs)
    ax.set_facecolor("#0D1B2A")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", color="white", pad=10,
                 bbox=dict(boxstyle="round,pad=0.4", fc="#1B2A3B", ec="none"))
    rng    = np.random.default_rng(99)
    placed = []

    def overlaps(x, y, fs):
        w = h = fs * 0.55
        for ex, ey, efs in placed:
            ew = eh = efs * 0.55
            if abs(x-ex) < (w+ew)/2+1 and abs(y-ey) < (h+eh)/2+1:
                return True
        return False

    for i, (word, freq) in enumerate(zip(words, freqs)):
        norm = (freq - min_f) / max(max_f - min_f, 1)
        fs   = 8 + norm * 22
        col  = _PALETTE[i % len(_PALETTE)]
        for _ in range(200):
            x, y = rng.uniform(8, 92), rng.uniform(8, 92)
            if not overlaps(x, y, fs):
                placed.append((x, y, fs))
                rot = 0 if rng.random() > 0.25 else 90
                ax.text(x, y, word, fontsize=fs, color=col,
                        ha="center", va="center", rotation=rot,
                        fontweight="bold" if norm > 0.6 else "normal",
                        alpha=0.85 + 0.15 * norm)
                break

# =====================================================================
# 8. DASHBOARD
# =====================================================================
def build_dashboard(df: pd.DataFrame) -> Path:
    fig = plt.figure(figsize=(20, 24), facecolor="#0D1B2A")
    gs  = gridspec.GridSpec(4, 2, figure=fig,
                            hspace=0.45, wspace=0.3,
                            top=0.94, bottom=0.04,
                            left=0.06, right=0.96)

    # Tieu de
    fig.text(0.5, 0.970, "VietNews Insight",
             ha="center", va="top", fontsize=28, fontweight="bold", color="#00D4FF")
    fig.text(0.5, 0.955,
             "He thong phan tich xu huong thi truong - VnExpress & VietnamNet",
             ha="center", va="top", fontsize=13, color="#A8B2C1")
    fig.text(0.5, 0.940,
             f"Cap nhat: {datetime.date.today():%d/%m/%Y}  |  Tu dong thu thap {SCHEDULE_TIME} moi ngay",
             ha="center", va="top", fontsize=10, color="#6B7A8D")

    # WordCloud 7 ngay
    ax1 = fig.add_subplot(gs[0, :])
    draw_wordcloud_matplotlib(count_keywords(df, 7),  ax1, "[WordCloud]  Tu Khoa Nong - 7 Ngay Qua")

    # WordCloud 30 ngay
    ax2 = fig.add_subplot(gs[1, :])
    draw_wordcloud_matplotlib(count_keywords(df, 30), ax2, "[WordCloud]  Tu Khoa Nong - 30 Ngay Qua")

    # Line chart
    ax3 = fig.add_subplot(gs[2, :])
    ax3.set_facecolor("#111D2B")
    TRACK  = ["Lai suat", "Vang", "Bat dong san", "VN-Index", "Ty gia"]
    COLORS = ["#E63946","#F4A261","#06D6A0","#00B4D8","#9B5DE5"]
    for kw, col in zip(TRACK, COLORS):
        s = keyword_monthly(df, kw)
        if s.empty:
            continue
        x, y = [str(p) for p in s.index], s.values
        ax3.plot(x, y, marker="o", linewidth=2.5, markersize=6,
                 color=col, label=kw, alpha=0.9)
        ax3.fill_between(range(len(x)), y, alpha=0.08, color=col)
    ax3.set_title("[Line Chart]  Tan Suat Tu Khoa Theo Thang",
                  fontsize=14, fontweight="bold", color="white", pad=10)
    ax3.tick_params(colors="#8899AA", labelsize=9)
    for sp in ax3.spines.values():
        sp.set_edgecolor("#1E3248")
    ax3.grid(axis="y", color="#1E3248", linestyle="--", alpha=0.6)
    ax3.set_ylabel("So lan xuat hien", color="#8899AA", fontsize=10)
    ax3.legend(loc="upper left", framealpha=0.2, labelcolor="white",
               fontsize=9, facecolor="#1B2A3B", edgecolor="#2D4057")
    plt.setp(ax3.get_xticklabels(), rotation=30, ha="right")

    # Bar chart
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.set_facecolor("#111D2B")
    top10   = count_keywords(df, 30).most_common(10)
    words10 = [w for w, _ in reversed(top10)]
    freqs10 = [f for _, f in reversed(top10)]
    bars = ax4.barh(words10, freqs10,
                    color=plt.cm.plasma(np.linspace(0.2, 0.9, len(words10))),
                    edgecolor="none", height=0.65)
    for bar, val in zip(bars, freqs10):
        ax4.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                 f"{val}", va="center", ha="left", color="white", fontsize=8)
    ax4.set_title("[Bar Chart]  Top 10 Tu Khoa (30 Ngay)",
                  fontsize=12, fontweight="bold", color="white", pad=10)
    ax4.tick_params(colors="#8899AA", labelsize=9)
    for sp in ax4.spines.values():
        sp.set_edgecolor("#1E3248")
    ax4.grid(axis="x", color="#1E3248", linestyle="--", alpha=0.5)
    ax4.set_xlabel("Tan suat", color="#8899AA", fontsize=9)

    # Pie chart
    ax5 = fig.add_subplot(gs[3, 1])
    ax5.set_facecolor("#111D2B")
    src_counts = df["source"].value_counts()
    wedges, texts, autotexts = ax5.pie(
        src_counts.values,
        labels=src_counts.index,
        autopct="%1.1f%%",
        colors=["#00B4D8","#E63946","#06D6A0","#F4A261"][:len(src_counts)],
        startangle=140,
        wedgeprops=dict(edgecolor="#0D1B2A", linewidth=2),
        textprops=dict(color="white", fontsize=10),
    )
    for at in autotexts:
        at.set_fontsize(9)
        at.set_color("#1B2A3B")
        at.set_fontweight("bold")
    ax5.set_title("[Pie Chart]  Ty Le Nguon Tin",
                  fontsize=12, fontweight="bold", color="white", pad=10)

    out = OUTPUT_DIR / "vietnews_insight_dashboard.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Dashboard luu tai: {out}")
    return out


def export_reports(df: pd.DataFrame):
    # Top keywords tuan
    kw_path = OUTPUT_DIR / "top_keywords_week.csv"
    pd.DataFrame(count_keywords(df, 7).most_common(50),
                 columns=["keyword", "frequency"]
                 ).to_csv(kw_path, index=False, encoding="utf-8-sig")
    print(f"Top keywords: {kw_path}")

    # Xu huong theo thang
    rows = []
    for kw in KEYWORDS:
        for period, cnt in keyword_monthly(df, kw).items():
            rows.append({"keyword": kw, "month": str(period), "count": cnt})
    trend_path = OUTPUT_DIR / "keyword_monthly_trend.csv"
    pd.DataFrame(rows).to_csv(trend_path, index=False, encoding="utf-8-sig")
    print(f"Xu huong thang: {trend_path}")
    return kw_path, trend_path

# =====================================================================
# AUTOMATION A1 — EMAIL
# =====================================================================

# =====================================================================
# AUTOMATION — SCHEDULER CHAY NEN (background thread)
# =====================================================================
import threading
import time

SCHEDULE_TIME = "08:00"   # Doi gio chay tai day (HH:MM)


def _run_pipeline():
    """Pipeline day du: thu thap -> phan tich -> ve -> xuat CSV."""
    print("=" * 55)
    print("[Pipeline] Bat dau")
    print("=" * 55)

    print("[1/4] Thu thap du lieu...")
    collect_daily()

    csv_files = sorted(DATA_DIR.glob("articles_*.csv"))
    if csv_files:
        df = pd.concat([pd.read_csv(f) for f in csv_files], ignore_index=True)
        df["date"] = pd.to_datetime(df["date"])
        print(f"       Doc {len(df)} bai tu {len(csv_files)} file CSV")
    else:
        print("       Dung du lieu mau (90 ngay)...")
        df = generate_sample_data(90)
        print(f"       Tao {len(df)} bai mau")

    print("[2/4] Phan tich tu khoa...")
    c7 = count_keywords(df, 7)
    print(f"       Top 5: {c7.most_common(5)}")

    print("[3/4] Ve Dashboard...")
    dash_path = build_dashboard(df)

    print("[4/4] Xuat bao cao CSV...")
    kw_path, trend_path = export_reports(df)

    print("[Pipeline] Hoan tat!")
    return dash_path, kw_path, trend_path


def _scheduler_loop():
    """Kiem tra gio moi 30 giay, chay pipeline dung SCHEDULE_TIME."""
    print(f"[Scheduler] Da khoi dong | lich trinh: {SCHEDULE_TIME} hang ngay")
    last_run_date = None
    while True:
        now   = datetime.datetime.now()
        today = now.date()
        hhmm  = now.strftime("%H:%M")
        if hhmm == SCHEDULE_TIME and last_run_date != today:
            last_run_date = today
            print(f"[Scheduler] {SCHEDULE_TIME} — bat dau pipeline tu dong...")
            try:
                _run_pipeline()
            except Exception as e:
                print(f"[Scheduler][ERROR] Pipeline loi: {e}")
        time.sleep(30)


def setup_schedule():
    """Chay scheduler trong background thread, giu main thread song."""
    t = threading.Thread(target=_scheduler_loop,
                         daemon=True, name="VietNewsScheduler")
    t.start()
    print(f"""
  +--------------------------------------------+
  |  SCHEDULER DANG CHAY NEN                  |
  |  Pipeline tu dong chay luc: {SCHEDULE_TIME}         |
  |  Doi gio: sua SCHEDULE_TIME trong script  |
  |  Ctrl+C de dung                           |
  +--------------------------------------------+
""")
    try:
        while True:
            time.sleep(60)
    except KeyboardInterrupt:
        print("\n[Scheduler] Da dung (Ctrl+C).")


# =====================================================================
# MAIN
# =====================================================================
def main():
    if "--collect" in sys.argv:
        collect_daily()
        return

    if "--schedule" in sys.argv:
        setup_schedule()
        return

    # Chay thu cong 1 lan
    dash_path, kw_path, trend_path = _run_pipeline()

    print(f"""
  Hoan tat! Ket qua:
    Dashboard  : {dash_path}
    Keywords   : {kw_path}
    Trend CSV  : {trend_path}

  Bat scheduler 08:00 hang ngay:
    python vietnews_insight.py --schedule

  Chi thu thap du lieu:
    python vietnews_insight.py --collect

  Doi gio chay: sua SCHEDULE_TIME = "HH:MM" trong script.
""")


if __name__ == "__main__":
    main()