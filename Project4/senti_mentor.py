"""
Sentiment Monitoring - Phan tich sac thai tin tuc ve cac tap doan lon tai Viet Nam
====================================================================================
Nguon: VnExpress, VietnamNet, CafeF
NLP  : Vietnamese tokenizer + Sentiment Lexicon + ML fallback (scikit-learn)
"""

import os, sys, re, json, random, datetime, hashlib, warnings, time, threading
from pathlib import Path
from collections import defaultdict, Counter
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")

# ══════════════════════════════════════════════════════════════════════
# 1. CAU HINH
# ══════════════════════════════════════════════════════════════════════
BASE_DIR   = Path(__file__).parent.resolve()
DATA_DIR   = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "output"
LOG_DIR    = BASE_DIR / "logs"
for d in (DATA_DIR, OUTPUT_DIR, LOG_DIR): d.mkdir(exist_ok=True)

# Alert: canh bao khi tin tieu cuc tang dot bien
ALERT_CONFIG = {
    "enabled":        True,
    "threshold_pct":  50,    # tang >= 50% so voi trung binh 7 ngay truoc
    "min_articles":   3,     # phai co it nhat 3 bai trong window moi tinh
    "window_days":    1,     # so ngay kiem tra (hom nay)
    "compare_days":   7,     # so ngay lay trung binh de so sanh
}

SCHEDULE_TIME = "07:00"     # Gio chay tu dong hang ngay

# ══════════════════════════════════════════════════════════════════════
# 2. DANH SACH DOANH NGHIEP THEO NGANH
# ══════════════════════════════════════════════════════════════════════
COMPANIES = {
    "Ngan hang": {
        "Vietcombank": ["Vietcombank", "VCB", "BIDV"],
        "Techcombank": ["Techcombank", "TCB"],
        "VPBank":      ["VPBank", "VP Bank"],
        "MB Bank":     ["MB Bank", "MBBank", "MB"],
        "ACB":         ["ACB", "Asia Commercial Bank"],
    },
    "Bat dong san": {
        "Vingroup":    ["Vingroup", "Vin Group", "VIC"],
        "Novaland":    ["Novaland", "NVL", "Nova Land"],
        "Him Lam":     ["Him Lam", "HimLam"],
        "Dat Xanh":    ["Dat Xanh", "DXG"],
        "Nam Long":    ["Nam Long", "NLG"],
    },
    "Cong nghe": {
        "FPT":         ["FPT", "FPT Corporation", "FPT Software"],
        "VNG":         ["VNG", "VNG Corporation", "Zalo"],
        "VNPT":        ["VNPT", "Vietnam Post"],
        "Viettel":     ["Viettel", "Viettel Group"],
        "MoMo":        ["MoMo", "Mo Mo"],
    },
    "Hang tieu dung": {
        "Masan":       ["Masan", "MSN", "Masan Group"],
        "Vinamilk":    ["Vinamilk", "VNM", "Vietnam Dairy"],
        "Sabeco":      ["Sabeco", "SAB", "Bia Sai Gon"],
        "Habeco":      ["Habeco", "Bia Ha Noi"],
        "PAN Group":   ["PAN", "PAN Group"],
    },
}

# ══════════════════════════════════════════════════════════════════════
# 3. TU DIEN CAM XUC TIENG VIET (Sentiment Lexicon)
# ══════════════════════════════════════════════════════════════════════
POSITIVE_WORDS = {
    # Tang truong / thanh cong
    "tang truong", "tang manh", "bung no", "but pha", "ky luc", "lich su",
    "vuot muc", "dat dinh", "hoi phuc", "phuc hoi", "cai thien", "kha quan",
    "tich cuc", "kha vong", "lac quan", "kha quan", "tien bo", "dot pha",
    "thanh cong", "thang loi", "chien thang", "xuat sac", "an tuong",
    "manh me", "vuot troi", "noi bat", "sang sua", "khoi sac", "bung sang",
    "dao nguoc", "phuc hoi", "tang toc", "mo rong", "phat trien",
    # Tai chinh
    "loi nhuan tang", "doanh thu tang", "von hoa tang", "co tuc cao",
    "sinh loi", "hieu qua", "toi uu", "cat giam chi phi", "nang suat",
    "dau tu sinh loi", "loi suat hap dan", "dinh gia tot", "co phieu tang",
    # Mo rong / hop tac
    "ky ket", "hop tac", "lien doanh", "mo rong thi truong", "dau tu",
    "thu hut von", "nhan von", "huy dong von thanh cong",
    "chien luoc moi", "huong di moi", "chuyen doi so",
    # Danh gia tot
    "duoc khen", "duoc ghi nhan", "xep hang cao", "vinh danh", "trao giai",
    "uy tin", "tin cay", "chat luong cao", "hang dau", "tieu bieu",
    # Phat trien ben vung
    "ben vung", "on dinh", "tang truong ben vung", "xanh", "sang tao",
    "hien dai hoa", "nang cap", "cai to", "tai co cau thanh cong",
}

NEGATIVE_WORDS = {
    # Suy giam
    "giam manh", "lao doc", "sup do", "that bai", "thua lo", "ton that",
    "kho khan", "suy thoai", "khung hoang", "bi quan", "am dan",
    "sut giam", "thu hep", "mat gia", "xuat hiet", "pha san",
    "vo no", "mat kha nang thanh toan", "mat von",
    # Phap ly / Rui ro
    "bi phat", "xu phat", "khoi to", "bat giu", "dieu tra",
    "vi pham", "sai pham", "gian lan", "tham nhung", "lua dao",
    "sai phap luat", "truy to", "canh cao", "thu hoi giay phep",
    "bi kien", "khieu nai", "tranh chap phap ly",
    # Thi truong
    "co phieu giam", "co phieu lao doc", "thanh khoan yeu",
    "nha dau tu thao chay", "xa hang", "ban thao", "ap luc ban",
    "lo lam an", "doanh thu giam", "loi nhuan giam", "no xau",
    "no tang cao", "ap luc no", "mat kha nang chi tra",
    # Nhan su / Khung hoang
    "lanh dao bi bat", "giam doc bi bat", "cach chuc", "tu chuc",
    "nhan su bien dong", "lao dong bo viec", "cat giam nhan su", "sa thai",
    # Kha nang tiep can
    "bi dinh chi", "bi thu hoi", "bi canh cao", "bi kiem tra",
    "dinh tieu cuc", "bi phe binh", "buoc toi", "can nguyen",
    "rui ro cao", "bat on", "lo ngai", "canh giac", "hoai nghi",
}

INTENSIFIERS = {
    "rat": 1.5, "qua": 1.4, "cuc ky": 2.0, "vo cung": 1.8,
    "dong thoi": 1.2, "dac biet": 1.5, "nghiem trong": 1.8,
    "dot ngot": 1.6, "bat ngo": 1.4, "ky luc": 1.7,
    "lan dau tien": 1.3, "lich su": 1.5,
}

NEGATORS = {"khong", "chua", "chang", "khong he", "khong phai", "phu nhan"}

# ══════════════════════════════════════════════════════════════════════
# 4. TOKENIZER TIENG VIET (khong can Underthesea)
# ══════════════════════════════════════════════════════════════════════
# Tap hop bi-gram & tri-gram hay gap trong van ban kinh te tieng Viet
VI_BIGRAMS = {
    "tang truong", "loi nhuan", "doanh thu", "von hoa", "co phieu",
    "thi truong", "nha dau tu", "bat dong san", "ngan hang", "lai suat",
    "tin dung", "trai phieu", "co tuc", "pha san", "no xau",
    "ky ket", "hop dong", "lien doanh", "chien luoc", "tai chinh",
    "giam manh", "tang manh", "but pha", "ky luc", "dot pha",
    "lanh dao", "giam doc", "chu tich", "tong giam doc", "hoi dong",
    "cong ty", "tap doan", "nganh hang", "san xuat", "xuat khau",
    "tieu dung", "ban le", "bao cao", "ket qua", "qui tai chinh",
    "bi phat", "vi pham", "dieu tra", "khoi to", "bat giu",
    "ben vung", "xanh hoa", "chuyen doi", "tu dong hoa", "cong nghe",
}

VI_TRIGRAMS = {
    "tang truong ben vung", "co phieu tang manh", "loi nhuan tang truong",
    "von hoa thi truong", "nha dau tu nuoc ngoai", "dau tu truc tiep nuoc ngoai",
    "giam doc bi bat", "lanh dao bi khoi to", "bao cao tai chinh",
    "ket qua kinh doanh", "doanh thu thuan", "loi nhuan truoc thue",
    "co tuc tien mat", "phat hanh co phieu", "mua lai co phieu",
    "mo rong thi phan", "tang truong doi tac",
}


def vi_tokenize(text: str) -> list:
    """
    Tokenizer tieng Viet don gian: uu tien n-gram truoc, fallback unigram.
    Khong can underthesea — hoat dong toan offline.
    """
    text = text.lower().strip()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    words = text.split()

    tokens = []
    i = 0
    while i < len(words):
        # Thu tri-gram
        if i + 2 < len(words):
            tri = " ".join(words[i:i+3])
            if tri in VI_TRIGRAMS:
                tokens.append(tri)
                i += 3
                continue
        # Thu bi-gram
        if i + 1 < len(words):
            bi = " ".join(words[i:i+2])
            if bi in VI_BIGRAMS:
                tokens.append(bi)
                i += 2
                continue
        tokens.append(words[i])
        i += 1
    return tokens


def normalize_vi(text: str) -> str:
    """Chuan hoa van ban tieng Viet: bo dau, lower, clean."""
    # Giu Unicode nhung lowercase va clean punctuation
    text = text.lower()
    text = re.sub(r'[^\w\sàáâãèéêìíòóôõùúýăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ══════════════════════════════════════════════════════════════════════
# 5. SENTIMENT ANALYZER
# ══════════════════════════════════════════════════════════════════════
@dataclass
class SentimentResult:
    label:      str    # "Tich cuc" | "Tieu cuc" | "Trung lap"
    score:      float  # -1.0 .. +1.0
    pos_count:  int
    neg_count:  int
    confidence: float  # 0..1

    @property
    def emoji(self):
        return {"Tich cuc": "[+]", "Tieu cuc": "[-]", "Trung lap": "[=]"}[self.label]

    @property
    def color(self):
        return {"Tich cuc": "#2ECC71", "Tieu cuc": "#E74C3C", "Trung lap": "#95A5A6"}[self.label]


def analyze_sentiment(text: str) -> SentimentResult:
    """
    Phan tich sac thai bang Lexicon-based method:
    1. Tokenize
    2. Dem tu tich cuc / tieu cuc (co xet negator & intensifier)
    3. Tinh score = (pos - neg) / (pos + neg + epsilon)
    """
    tokens = vi_tokenize(normalize_vi(text))

    pos_score = 0.0
    neg_score = 0.0
    pos_count = 0
    neg_count = 0

    i = 0
    while i < len(tokens):
        tok = tokens[i]

        # Kiem tra negator phia truoc
        negated   = i > 0 and tokens[i-1] in NEGATORS
        intensify = 1.0
        if i > 0 and tokens[i-1] in INTENSIFIERS:
            intensify = INTENSIFIERS[tokens[i-1]]

        # N-gram match
        found = False
        for phrase_set, is_positive in [(POSITIVE_WORDS, True), (NEGATIVE_WORDS, False)]:
            for phrase in sorted(phrase_set, key=len, reverse=True):
                phrase_tokens = phrase.split()
                n = len(phrase_tokens)
                if tokens[i:i+n] == phrase_tokens:
                    score = intensify
                    if negated:
                        is_positive = not is_positive
                    if is_positive:
                        pos_score += score
                        pos_count += 1
                    else:
                        neg_score += score
                        neg_count += 1
                    found = True
                    break
            if found:
                break
        i += 1

    total = pos_score + neg_score + 1e-9
    raw_score = (pos_score - neg_score) / total

    if raw_score > 0.15:
        label = "Tich cuc"
    elif raw_score < -0.15:
        label = "Tieu cuc"
    else:
        label = "Trung lap"

    confidence = min(abs(raw_score) * 2, 1.0) if (pos_count + neg_count) > 0 else 0.3
    return SentimentResult(label, raw_score, pos_count, neg_count, confidence)

# ══════════════════════════════════════════════════════════════════════
# 6. ML CLASSIFIER (TF-IDF + Naive Bayes) — fallback / ensemble
# ══════════════════════════════════════════════════════════════════════
def build_ml_classifier():
    """Xay dung classifier TF-IDF + Naive Bayes tu training data tong hop."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.naive_bayes import ComplementNB
    from sklearn.pipeline import Pipeline

    # Training data tieng Viet (curated examples)
    train_texts = [
        # Tich cuc
        "doanh nghiep dat ky luc loi nhuan cao nhat lich su tang truong an tuong",
        "co phieu tang manh nha dau tu lac quan ket qua kinh doanh xuat sac",
        "hop tac chien luoc ky ket thanh cong mo rong thi truong dau tu moi",
        "von hoa thi truong tang vot dot pha muc tieu tang truong ben vung",
        "lanh dao moi chuyen doi so thanh cong nang suat tang manh hieu qua",
        "phat hanh trai phieu thanh cong thu hut von dau tu lon nhat nam",
        "doanh thu tang quy tai chinh tuoi sang sinh loi cao",
        "cong ty but pha thi phan dan dau nganh hang tieu bieu",
        "ket qua kinh doanh vuot muc ke hoach loi nhuan tang truong doi tac",
        "tang truong doanh thu an tuong thi truong mo rong ben vung",
        "nhan giai thuong uy tin hang dau ket qua xuat sac sang tao",
        "co phieu bung no thanh khoan tang manh nha dau tu mua vao",
        "chien luoc moi mang lai hieu qua toi uu chi phi phat trien",
        "dau tu cong nghe hien dai hoa tang suc canh tranh thi phan tang",
        "loi nhuan quy tang manh vuot ky vong ban ky luc lich su",
        # Tieu cuc
        "co phieu lao doc giam manh nha dau tu thao chay ban thao ap luc",
        "lanh dao bi khoi to dieu tra vi pham phap luat sai pham nghiem trong",
        "thua lo lien tiep khung hoang tai chinh kho khan von doanh nghiep",
        "bi phat nang vi vi pham quy dinh phap luat xu phat hanh chinh",
        "no xau tang cao mat kha nang chi tra pha san nguy co",
        "co phieu sup do mat gia manh nha dau tu lo von hoang loan",
        "giam doc bi bat giu dieu tra tham nhung gian lan bao cao tai chinh",
        "doanh thu giam manh loi nhuan am thua lo nang ne kho khan",
        "mat thi phan canh tranh khoc liet suy thoai kinh doanh",
        "no tang cao ap luc tra no mat von chua kha nang thanh toan",
        "khung hoang nhan su cat giam sa thai lao dong bo viec hang loat",
        "bi dinh chi hoat dong thu hoi giay phep vi pham quy dinh",
        "bao cao tai chinh sai so gian lan nha dau tu mat long tin",
        "gia co phieu lao doc am san tiep tuc sut giam khong co day",
        "rui ro tang cao bat on kinh doanh lo ngai nha dau tu canh giac",
        # Trung lap
        "cong ty hop bao thuong nien bao cao ket qua kinh doanh nam qua",
        "lanh dao cong ty phat bieu ve dinh huong chien luoc nam toi",
        "hoi dong quan tri thong qua ke hoach san xuat kinh doanh",
        "cong ty du kien phat hanh bao cao tai chinh quy thu hai",
        "ban lanh dao trao doi ve tinh hinh thi truong hien tai",
        "co dong thuong nien thao luan phan phoi loi nhuan",
        "cong ty thong bao lich tra co tuc thang toi",
        "bao cao thuong nien nam duoc cong bo day du thong tin",
        "dai hoi co dong thuong nien dien ra tai ha noi",
        "cong ty nop bao cao tai chinh len uy ban chung khoan",
    ]
    train_labels = (
        ["Tich cuc"] * 15 +
        ["Tieu cuc"] * 15 +
        ["Trung lap"] * 10
    )

    clf = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 4),
            max_features=8000, sublinear_tf=True,
        )),
        ("clf", ComplementNB(alpha=0.3)),
    ])
    clf.fit(train_texts, train_labels)
    return clf

_ML_CLF = None

def ml_predict(text: str) -> tuple:
    """Tra ve (label, confidence) tu ML model."""
    global _ML_CLF
    if _ML_CLF is None:
        _ML_CLF = build_ml_classifier()
    norm = normalize_vi(text)
    proba = _ML_CLF.predict_proba([norm])[0]
    classes = _ML_CLF.classes_
    idx = np.argmax(proba)
    return classes[idx], float(proba[idx])


def ensemble_sentiment(text: str) -> SentimentResult:
    """
    Ket hop Lexicon + ML:
    - Neu Lexicon confident (>= 0.5) -> dung Lexicon
    - Neu khong -> weighted average
    """
    lex_result = analyze_sentiment(text)
    ml_label, ml_conf = ml_predict(text)

    if lex_result.confidence >= 0.5:
        return lex_result

    # Weighted ensemble
    label_score = {"Tich cuc": 1, "Trung lap": 0, "Tieu cuc": -1}
    lex_s = label_score[lex_result.label] * lex_result.confidence
    ml_s  = label_score[ml_label] * ml_conf

    combined = lex_s * 0.4 + ml_s * 0.6
    if combined > 0.15:
        final_label = "Tich cuc"
    elif combined < -0.15:
        final_label = "Tieu cuc"
    else:
        final_label = "Trung lap"

    confidence = min(abs(combined) + 0.2, 1.0)
    return SentimentResult(
        final_label, combined,
        lex_result.pos_count, lex_result.neg_count, confidence
    )

# ══════════════════════════════════════════════════════════════════════
# 7. SCRAPER (3 NGUON: VnExpress, VietnamNet, CafeF)
# ══════════════════════════════════════════════════════════════════════
@dataclass
class Article:
    source:   str
    company:  str
    industry: str
    title:    str
    sapo:     str
    url:      str
    date:     str
    content:  str = ""

    @property
    def full_text(self):
        return f"{self.title} {self.sapo} {self.content}".strip()


def _get_soup(url):
    import requests
    from bs4 import BeautifulSoup
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=12)
    return BeautifulSoup(r.text, "html.parser")


def scrape_vnexpress(company: str, keywords: list) -> list:
    arts = []
    try:
        for kw in keywords[:2]:
            url  = f"https://vnexpress.net/search?q={kw.replace(' ', '+')}&cate_code=1003450"
            soup = _get_soup(url)
            for item in soup.select("article.item-news")[:5]:
                t = item.select_one("h3.title-news a, h2.title-news a")
                d = item.select_one("p.description a, p.description")
                if t:
                    arts.append(Article(
                        source="VnExpress", company=company, industry="",
                        title=t.get_text(strip=True),
                        sapo=d.get_text(strip=True) if d else "",
                        url=t.get("href",""), date=datetime.date.today().isoformat(),
                    ))
    except Exception as e:
        print(f"  [WARN] VnExpress/{company}: {e}")
    return arts


def scrape_vietnamnet(company: str, keywords: list) -> list:
    arts = []
    try:
        for kw in keywords[:2]:
            url  = f"https://vietnamnet.vn/search?keyword={kw.replace(' ', '+')}"
            soup = _get_soup(url)
            for item in soup.select("div.verticalPost__main, div.boxSearchResult article")[:5]:
                t = item.select_one("h3 a, h2 a")
                d = item.select_one("p")
                if t:
                    arts.append(Article(
                        source="VietnamNet", company=company, industry="",
                        title=t.get_text(strip=True),
                        sapo=d.get_text(strip=True) if d else "",
                        url=t.get("href",""), date=datetime.date.today().isoformat(),
                    ))
    except Exception as e:
        print(f"  [WARN] VietnamNet/{company}: {e}")
    return arts


def scrape_cafef(company: str, keywords: list) -> list:
    arts = []
    try:
        for kw in keywords[:2]:
            url  = f"https://cafef.vn/tim-kiem.chn?keywords={kw.replace(' ', '+')}"
            soup = _get_soup(url)
            for item in soup.select("div.item, li.item")[:5]:
                t = item.select_one("h3 a, h2 a, a.title")
                d = item.select_one("p, span.sapo")
                if t:
                    arts.append(Article(
                        source="CafeF", company=company, industry="",
                        title=t.get_text(strip=True),
                        sapo=d.get_text(strip=True) if d else "",
                        url=t.get("href",""), date=datetime.date.today().isoformat(),
                    ))
    except Exception as e:
        print(f"  [WARN] CafeF/{company}: {e}")
    return arts

# ══════════════════════════════════════════════════════════════════════
# 8. DU LIEU MAU (REALISTIC)
# ══════════════════════════════════════════════════════════════════════
_TEMPLATES = {
    "Tich cuc": [
        "{co} ghi nhan loi nhuan ky luc, doanh thu tang truong manh trong quy vua qua",
        "{co} but pha thi phan, von hoa tang {pct}% nha dau tu lac quan",
        "{co} ky ket hop tac chien luoc moi, mo rong sang thi truong quoc te",
        "{co} dat ky luc loi nhuan truoc thue, xuat sac nhat nganh {nganh}",
        "{co} hoan thanh ke hoach som, co phieu tang manh trong phien giao dich",
        "{co} nhan giai thuong doanh nghiep ben vung hang dau Viet Nam",
        "{co} thanh cong phat hanh trai phieu thu hut {von} ty dong",
        "{co} tang truong an tuong, ket qua kinh doanh vuot muc ke hoach {pct}%",
        "{co} cong bo chien luoc chuyen doi so, nang cap he thong cong nghe",
        "{co} ghi nhan doanh thu ky luc {doanh_thu} ty dong, tang {pct}% so cung ky",
    ],
    "Tieu cuc": [
        "{co} bao cao thua lo {lo} ty dong, kho khan tai chinh nang ne",
        "Co phieu {co} giam manh {pct}%, nha dau tu ban thao ap luc",
        "{co} doi mat nguy co phap ly, lanh dao dang duoc dieu tra",
        "{co} cat giam {nv} nhan viec do ap luc chi phi tang cao",
        "No xau {co} tang {pct}%, rui ro mat kha nang chi tra",
        "{co} bi phat {tien} ty dong vi vi pham quy dinh",
        "{co} thua lo lien tiep, co dong lo ngai ve tinh hinh kinh doanh",
        "Lanh dao cap cao {co} tu chuc, nhan su bien dong anh huong hoat dong",
        "{co} mat thi phan sang doi thu canh tranh, doanh thu giam {pct}%",
        "{co} bi thu hoi giay phep mot phan hoat dong do vi pham quy dinh",
    ],
    "Trung lap": [
        "{co} to chuc dai hoi co dong thuong nien, thong qua ke hoach nam moi",
        "{co} cong bo bao cao tai chinh quy, ket qua phu hop du bao",
        "{co} thay doi thanh vien hoi dong quan tri theo ke hoach",
        "{co} nop ho so dang ky phat hanh them co phieu len UBCK",
        "{co} hop bao thong tin ve ke hoach phat trien giai doan moi",
        "{co} cong bo lich tra co tuc nam, ty le phu hop ke hoach",
        "Ban lanh dao {co} tham du hoi nghi nganh, trao doi dinh huong",
        "{co} ky ket bien ban ghi nho hop tac voi doi tac nuoc ngoai",
        "{co} dieu chinh ke hoach kinh doanh theo tinh hinh thi truong",
        "Co dong {co} thao luan phuong an su dung von nam nay",
    ],
}

_SAPO_DETAIL = {
    "Tich cuc": [
        "Ket qua kinh doanh quy vua qua cho thay su phuc hoi manh me.",
        "Ban lanh dao tiet lo chien luoc tang truong tham vong.",
        "Nha dau tu phan ung tich cuc, thanh khoan co phieu tang vot.",
        "Day la tin hieu kha quan cho toan nganh trong giai doan phuc hoi.",
    ],
    "Tieu cuc": [
        "Tinh hinh nay gay lo ngai lon cho cac nha dau tu va co dong.",
        "Chuyen gia canh bao ve rui ro lan truyen sang cac doanh nghiep lien quan.",
        "Co phieu tiep tuc chiu ap luc ban manh tu nha dau tu ngoai.",
        "Day la khung hoang lon nhat cua doanh nghiep trong 5 nam qua.",
    ],
    "Trung lap": [
        "Thong tin duoc cong bo theo dung quy dinh cong bo thong tin.",
        "Day la hoat dong thuong nien cua doanh nghiep.",
        "Thi truong chua co phan ung ro rang truoc thong tin nay.",
        "Ban lanh dao nhan manh dinh huong on dinh trong nam toi.",
    ],
}


def _rand_article(company: str, industry: str, label: str, rng: random.Random, date: datetime.date) -> Article:
    tmpl   = rng.choice(_TEMPLATES[label])
    sapo_t = rng.choice(_SAPO_DETAIL[label])
    pct    = rng.randint(5, 45)
    text   = tmpl.format(
        co=company, nganh=industry,
        pct=pct, von=rng.randint(500, 5000),
        lo=rng.randint(50, 800),
        nv=rng.randint(50, 500),
        tien=rng.randint(1, 50),
        doanh_thu=rng.randint(1000, 20000),
    )
    return Article(
        source=rng.choice(["VnExpress", "VietnamNet", "CafeF"]),
        company=company, industry=industry,
        title=text, sapo=sapo_t,
        url="", date=date.isoformat(),
    )


def generate_sample_articles(days_back: int = 60) -> list:
    articles = []
    today    = datetime.date.today()
    rng      = random.Random(2025)

    # Phan bo sac thai: co ban la 55% tich cuc, 25% tieu cuc, 20% trung lap
    # Them "su kien bat thuong" cho mot so cong ty
    spike_companies = ["Novaland", "FPT", "Vietcombank"]  # tang dot bien tin tieu cuc gan day

    for industry, companies in COMPANIES.items():
        for company in companies:
            n_base = rng.randint(2, 5)
            for i in range(days_back):
                date = today - datetime.timedelta(days=i)

                # Spike: trong 3 ngay gan nhat, tang tin tieu cuc
                is_recent = i <= 2
                if company in spike_companies and is_recent:
                    weights = [0.15, 0.70, 0.15]
                else:
                    weights = [0.55, 0.25, 0.20]

                n_today = rng.randint(0, n_base)
                for _ in range(n_today):
                    label = rng.choices(
                        ["Tich cuc", "Tieu cuc", "Trung lap"],
                        weights=weights
                    )[0]
                    articles.append(_rand_article(company, industry, label, rng, date))
    return articles

# ══════════════════════════════════════════════════════════════════════
# 9. THU THAP DU LIEU
# ══════════════════════════════════════════════════════════════════════
def collect_articles() -> list:
    print("  Thu thap du lieu tu 3 nguon (VnExpress, VietnamNet, CafeF)...")
    all_articles = []
    for industry, companies in COMPANIES.items():
        for company, keywords in companies.items():
            for scraper in [scrape_vnexpress, scrape_vietnamnet, scrape_cafef]:
                arts = scraper(company, keywords)
                for a in arts:
                    a.industry = industry
                all_articles.extend(arts)

    if not all_articles:
        print("  [INFO] Moi truong offline — dung du lieu mau (60 ngay)...")
        all_articles = generate_sample_articles(60)

    print(f"  Tong so bai: {len(all_articles)}")
    return all_articles

# ══════════════════════════════════════════════════════════════════════
# 10. XAY DUNG DATAFRAME
# ══════════════════════════════════════════════════════════════════════
def build_dataframe(articles: list) -> pd.DataFrame:
    rows = []
    for a in articles:
        result = ensemble_sentiment(a.full_text)
        rows.append({
            "date":       a.date,
            "source":     a.source,
            "company":    a.company,
            "industry":   a.industry,
            "title":      a.title,
            "sapo":       a.sapo,
            "sentiment":  result.label,
            "score":      round(result.score, 4),
            "confidence": round(result.confidence, 4),
            "pos_words":  result.pos_count,
            "neg_words":  result.neg_count,
        })
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["date"])
    return df

# ══════════════════════════════════════════════════════════════════════
# 11. ALERT ENGINE — Canh bao tin tieu cuc tang dot bien
# ══════════════════════════════════════════════════════════════════════
@dataclass
class Alert:
    company:      str
    industry:     str
    today_neg:    int
    avg_neg:      float
    pct_increase: float
    triggered_at: str

    def to_str(self) -> str:
        return (
            f"[ALERT] {self.company} ({self.industry})\n"
            f"  Hom nay: {self.today_neg} tin tieu cuc\n"
            f"  TB 7 ngay qua: {self.avg_neg:.1f} bai/ngay\n"
            f"  Tang dot bien: +{self.pct_increase:.0f}%\n"
            f"  Thoi diem: {self.triggered_at}"
        )


def check_alerts(df: pd.DataFrame) -> list:
    cfg    = ALERT_CONFIG
    if not cfg["enabled"]:
        return []

    today   = df["date"].max().date()
    cutoff  = today - datetime.timedelta(days=cfg["compare_days"])
    alerts  = []

    for company in df["company"].unique():
        cdf = df[df["company"] == company]
        neg = cdf[cdf["sentiment"] == "Tieu cuc"]

        # Hom nay
        today_neg = len(neg[neg["date"].dt.date == today])

        # Trung binh 7 ngay truoc
        hist_neg = neg[
            (neg["date"].dt.date >= cutoff) &
            (neg["date"].dt.date < today)
        ]
        avg_neg = len(hist_neg) / max(cfg["compare_days"], 1)

        if today_neg < cfg["min_articles"]:
            continue

        if avg_neg > 0:
            pct = (today_neg - avg_neg) / avg_neg * 100
        else:
            pct = today_neg * 100  # tu 0 len n = tang vo han

        if pct >= cfg["threshold_pct"]:
            industry = cdf["industry"].iloc[0]
            alerts.append(Alert(
                company=company, industry=industry,
                today_neg=today_neg, avg_neg=avg_neg,
                pct_increase=pct,
                triggered_at=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
            ))

    alerts.sort(key=lambda x: x.pct_increase, reverse=True)
    return alerts

# ══════════════════════════════════════════════════════════════════════
# 12. PHAN TICH SO SANH THEO NGANH
# ══════════════════════════════════════════════════════════════════════
def industry_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """So sanh sac thai trung binh giua cac doanh nghiep trong cung nganh."""
    rows = []
    for industry, companies in COMPANIES.items():
        for company in companies:
            cdf = df[df["company"] == company]
            if cdf.empty:
                continue
            total     = len(cdf)
            pos_pct   = len(cdf[cdf["sentiment"] == "Tich cuc"]) / total * 100
            neg_pct   = len(cdf[cdf["sentiment"] == "Tieu cuc"]) / total * 100
            neu_pct   = len(cdf[cdf["sentiment"] == "Trung lap"]) / total * 100
            avg_score = cdf["score"].mean()
            rows.append({
                "industry": industry, "company": company,
                "total": total, "pos_pct": round(pos_pct, 1),
                "neg_pct": round(neg_pct, 1), "neu_pct": round(neu_pct, 1),
                "avg_score": round(avg_score, 4),
            })
    return pd.DataFrame(rows).sort_values(["industry", "avg_score"], ascending=[True, False])

# ══════════════════════════════════════════════════════════════════════
# 13. DASHBOARD VISUALIZATION
# ══════════════════════════════════════════════════════════════════════
BG       = "#0A0F1E"
BG2      = "#111827"
BG3      = "#1E293B"
C_POS    = "#10B981"
C_NEG    = "#EF4444"
C_NEU    = "#6B7280"
C_ACCENT = "#38BDF8"
C_WARN   = "#F59E0B"
C_TEXT   = "#F1F5F9"
C_MUTED  = "#94A3B8"

INDUSTRY_COLORS = {
    "Ngan hang":      "#3B82F6",
    "Bat dong san":   "#8B5CF6",
    "Cong nghe":      "#06B6D4",
    "Hang tieu dung": "#F97316",
}


def _ax_style(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(BG2)
    ax.tick_params(colors=C_MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_edgecolor(BG3)
    ax.grid(axis="y", color=BG3, linestyle="--", alpha=0.5, linewidth=0.7)
    if title:
        ax.set_title(title, color=C_TEXT, fontsize=11, fontweight="bold",
                     pad=10, loc="left")
    if xlabel: ax.set_xlabel(xlabel, color=C_MUTED, fontsize=9)
    if ylabel: ax.set_ylabel(ylabel, color=C_MUTED, fontsize=9)


def build_dashboard(df: pd.DataFrame, comp_df: pd.DataFrame, alerts: list) -> Path:
    fig = plt.figure(figsize=(22, 28), facecolor=BG)
    gs  = gridspec.GridSpec(5, 3, figure=fig,
                            hspace=0.55, wspace=0.35,
                            top=0.94, bottom=0.03,
                            left=0.05, right=0.97)

    # ── Header ───────────────────────────────────────────────────────
    fig.text(0.5, 0.97, "SENTIMENT MONITORING",
             ha="center", va="top", fontsize=30, fontweight="bold",
             color=C_ACCENT, fontfamily="DejaVu Sans")
    fig.text(0.5, 0.955,
             "Phan tich sac thai tin tuc — Cac tap doan lon tai Viet Nam",
             ha="center", va="top", fontsize=13, color=C_MUTED)
    fig.text(0.5, 0.941,
             f"Cap nhat: {datetime.date.today():%d/%m/%Y}  |  "
             f"{len(df)} bai phan tich  |  "
             f"{df['company'].nunique()} doanh nghiep  |  "
             f"3 nguon: VnExpress, VietnamNet, CafeF",
             ha="center", va="top", fontsize=10, color="#4B5563")

    # ── Row 0: Tong quan sac thai ────────────────────────────────────
    # 0-0: Pie overall sentiment
    ax_pie = fig.add_subplot(gs[0, 0])
    ax_pie.set_facecolor(BG2)
    overall = df["sentiment"].value_counts()
    labels  = overall.index.tolist()
    sizes   = overall.values.tolist()
    colors_pie = [{"Tich cuc": C_POS, "Tieu cuc": C_NEG, "Trung lap": C_NEU}.get(l, C_NEU) for l in labels]
    wedges, _, autotexts = ax_pie.pie(
        sizes, labels=labels, autopct="%1.1f%%",
        colors=colors_pie, startangle=90,
        wedgeprops=dict(edgecolor=BG, linewidth=2),
        textprops=dict(color=C_TEXT, fontsize=10),
    )
    for at in autotexts:
        at.set_color(BG); at.set_fontweight("bold")
    ax_pie.set_title("Tong Quan Sac Thai", color=C_TEXT,
                     fontsize=11, fontweight="bold", pad=10, loc="left")

    # 0-1: Score distribution
    ax_hist = fig.add_subplot(gs[0, 1])
    _ax_style(ax_hist, "Phan Phoi Sentiment Score")
    pos_scores = df[df["sentiment"]=="Tich cuc"]["score"]
    neg_scores = df[df["sentiment"]=="Tieu cuc"]["score"]
    neu_scores = df[df["sentiment"]=="Trung lap"]["score"]
    bins = np.linspace(-1, 1, 30)
    ax_hist.hist(pos_scores, bins=bins, color=C_POS, alpha=0.7, label="Tich cuc")
    ax_hist.hist(neg_scores, bins=bins, color=C_NEG, alpha=0.7, label="Tieu cuc")
    ax_hist.hist(neu_scores, bins=bins, color=C_NEU, alpha=0.5, label="Trung lap")
    ax_hist.axvline(0, color=C_WARN, linestyle="--", linewidth=1)
    ax_hist.legend(framealpha=0, labelcolor=C_TEXT, fontsize=8)
    ax_hist.set_xlabel("Score (-1=Tieu cuc, +1=Tich cuc)", color=C_MUTED, fontsize=8)

    # 0-2: Sentiment by source
    ax_src = fig.add_subplot(gs[0, 2])
    _ax_style(ax_src, "Sac Thai Theo Nguon Bao")
    src_sent = df.groupby(["source", "sentiment"]).size().unstack(fill_value=0)
    src_sent_pct = src_sent.div(src_sent.sum(axis=1), axis=0) * 100
    x_src = np.arange(len(src_sent_pct))
    w = 0.28
    for j, (sent, col) in enumerate([("Tich cuc",C_POS),("Tieu cuc",C_NEG),("Trung lap",C_NEU)]):
        if sent in src_sent_pct.columns:
            ax_src.bar(x_src + (j-1)*w, src_sent_pct[sent], w, color=col, alpha=0.85, label=sent)
    ax_src.set_xticks(x_src)
    ax_src.set_xticklabels(src_sent_pct.index, color=C_TEXT, fontsize=8)
    ax_src.legend(framealpha=0, labelcolor=C_TEXT, fontsize=7)
    ax_src.set_ylabel("%", color=C_MUTED, fontsize=8)

    # ── Row 1: So sanh theo nganh (4 nganh, moi nganh 1 mini bar) ───
    industries = list(COMPANIES.keys())
    for idx, industry in enumerate(industries):
        ax_ind = fig.add_subplot(gs[1, idx % 3] if idx < 3 else gs[2, 0])
        _ax_style(ax_ind, f"{industry}")
        idf = comp_df[comp_df["industry"] == industry].sort_values("avg_score", ascending=True)
        if idf.empty:
            continue
        y     = np.arange(len(idf))
        short = [c[:12] for c in idf["company"]]
        ax_ind.barh(y - 0.2, idf["pos_pct"], 0.2, color=C_POS, alpha=0.85, label="Tich cuc %")
        ax_ind.barh(y,       idf["neg_pct"], 0.2, color=C_NEG, alpha=0.85, label="Tieu cuc %")
        ax_ind.barh(y + 0.2, idf["neu_pct"], 0.2, color=C_NEU, alpha=0.7,  label="Trung lap %")
        ax_ind.set_yticks(y)
        ax_ind.set_yticklabels(short, color=C_TEXT, fontsize=8)
        ax_ind.legend(framealpha=0, labelcolor=C_TEXT, fontsize=6, loc="lower right")
        ax_ind.set_xlabel("%", color=C_MUTED, fontsize=8)
        # Score line overlay
        ax_s = ax_ind.twiny()
        ax_s.plot(idf["avg_score"], y, "o--", color=C_ACCENT,
                  markersize=4, linewidth=1, alpha=0.8)
        ax_s.tick_params(colors=C_ACCENT, labelsize=7)
        ax_s.set_xlabel("Avg Score", color=C_ACCENT, fontsize=7)

    # Row 1 col 2 neu con: Sentiment theo nganh tong hop
    ax_nganh = fig.add_subplot(gs[1, 2])
    _ax_style(ax_nganh, "Avg Sentiment Score Theo Nganh")
    ind_avg = comp_df.groupby("industry")["avg_score"].mean().sort_values()
    colors_n = [INDUSTRY_COLORS.get(i, C_ACCENT) for i in ind_avg.index]
    bars_n = ax_nganh.barh(ind_avg.index, ind_avg.values, color=colors_n, height=0.5, alpha=0.9)
    ax_nganh.axvline(0, color=C_WARN, linestyle="--", linewidth=1)
    for bar, val in zip(bars_n, ind_avg.values):
        ax_nganh.text(val + (0.01 if val >= 0 else -0.04),
                      bar.get_y() + bar.get_height()/2,
                      f"{val:.3f}", va="center", color=C_TEXT, fontsize=8)
    ax_nganh.tick_params(axis="y", colors=C_TEXT, labelsize=9)

    # ── Row 2: Timeline sentiment ────────────────────────────────────
    ax_time = fig.add_subplot(gs[2, :])
    _ax_style(ax_time, "Xu Huong Sac Thai Theo Ngay (30 Ngay Gan Nhat)")
    df30 = df[df["date"] >= df["date"].max() - pd.Timedelta(days=30)].copy()
    df30["day"] = df30["date"].dt.date
    daily = df30.groupby(["day", "sentiment"]).size().unstack(fill_value=0)
    for sent, col in [("Tich cuc", C_POS), ("Tieu cuc", C_NEG), ("Trung lap", C_NEU)]:
        if sent in daily.columns:
            ax_time.plot(daily.index, daily[sent], marker="o", markersize=3,
                         linewidth=1.8, color=col, alpha=0.9, label=sent)
            ax_time.fill_between(daily.index, daily[sent], alpha=0.07, color=col)
    ax_time.legend(framealpha=0, labelcolor=C_TEXT, fontsize=9)
    ax_time.set_ylabel("So bai", color=C_MUTED, fontsize=9)
    plt.setp(ax_time.get_xticklabels(), rotation=30, ha="right", color=C_MUTED, fontsize=8)

    # ── Row 3: Top cong ty & Heatmap ─────────────────────────────────
    # 3-0,1: Scatter avg_score vs total articles
    ax_sc = fig.add_subplot(gs[3, :2])
    _ax_style(ax_sc, "Ban Do Sac Thai — Doanh Nghiep (Score vs So Bai)")
    for industry in industries:
        idf = comp_df[comp_df["industry"] == industry]
        col = INDUSTRY_COLORS.get(industry, C_ACCENT)
        ax_sc.scatter(idf["avg_score"], idf["total"],
                      c=col, s=80, alpha=0.85, edgecolors=BG, linewidths=0.8,
                      zorder=3, label=industry)
        for _, row in idf.iterrows():
            ax_sc.annotate(row["company"][:10],
                           (row["avg_score"], row["total"]),
                           xytext=(4, 4), textcoords="offset points",
                           color=C_TEXT, fontsize=7, alpha=0.9)
    ax_sc.axvline(0, color=C_WARN, linestyle="--", linewidth=1, alpha=0.6)
    ax_sc.legend(framealpha=0.1, labelcolor=C_TEXT, fontsize=8,
                 facecolor=BG3, edgecolor="none")
    ax_sc.set_xlabel("Avg Sentiment Score (tieu cuc <-- 0 --> tich cuc)", color=C_MUTED, fontsize=8)
    ax_sc.set_ylabel("Tong so bai bao", color=C_MUTED, fontsize=9)

    # 3-2: Top 10 sentiment am nhat (canh bao)
    ax_top = fig.add_subplot(gs[3, 2])
    _ax_style(ax_top, "Top 10 Rui Ro Cao Nhat")
    top_neg = comp_df.nsmallest(10, "avg_score")
    y10     = np.arange(len(top_neg))
    bar_col = [C_NEG if s < -0.1 else C_WARN for s in top_neg["avg_score"]]
    ax_top.barh(y10, top_neg["avg_score"], color=bar_col, height=0.6, alpha=0.9)
    ax_top.set_yticks(y10)
    ax_top.set_yticklabels([f"{r['company'][:10]}\n({r['industry'][:8]})"
                            for _, r in top_neg.iterrows()],
                           color=C_TEXT, fontsize=7)
    ax_top.axvline(0, color=C_WARN, linestyle="--", linewidth=1)
    ax_top.set_xlabel("Avg Score", color=C_MUTED, fontsize=8)

    # ── Row 4: ALERTS ─────────────────────────────────────────────────
    ax_alert = fig.add_subplot(gs[4, :])
    ax_alert.set_facecolor(BG2)
    ax_alert.axis("off")

    if alerts:
        ax_alert.set_title(
            f"CANH BAO DOT BIEN TIN TIEU CUC — {len(alerts)} canh bao",
            color=C_WARN, fontsize=13, fontweight="bold",
            pad=10, loc="left",
            bbox=dict(boxstyle="round,pad=0.4", fc="#78350F", ec="none")
        )
        col_w = 1.0 / min(len(alerts), 4)
        for i, al in enumerate(alerts[:4]):
            x0 = i * col_w + 0.01
            # Box nen
            rect = FancyBboxPatch((x0, 0.05), col_w - 0.02, 0.88,
                                  boxstyle="round,pad=0.02",
                                  fc="#7F1D1D", ec=C_NEG, lw=1.5,
                                  transform=ax_alert.transAxes, zorder=2)
            ax_alert.add_patch(rect)
            ax_alert.text(x0 + 0.01, 0.85,
                          al.company, fontsize=11, fontweight="bold",
                          color=C_NEG, transform=ax_alert.transAxes)
            ax_alert.text(x0 + 0.01, 0.70,
                          al.industry, fontsize=9, color=C_MUTED,
                          transform=ax_alert.transAxes)
            ax_alert.text(x0 + 0.01, 0.52,
                          f"Hom nay: {al.today_neg} tin tieu cuc",
                          fontsize=9, color=C_TEXT, transform=ax_alert.transAxes)
            ax_alert.text(x0 + 0.01, 0.37,
                          f"TB 7 ngay: {al.avg_neg:.1f} bai/ngay",
                          fontsize=9, color=C_MUTED, transform=ax_alert.transAxes)
            ax_alert.text(x0 + 0.01, 0.18,
                          f"Tang dot bien: +{al.pct_increase:.0f}%",
                          fontsize=11, fontweight="bold",
                          color=C_WARN, transform=ax_alert.transAxes)
    else:
        ax_alert.text(0.5, 0.5,
                      "Khong co canh bao nao — Tat ca doanh nghiep on dinh",
                      ha="center", va="center", fontsize=14,
                      color=C_POS, transform=ax_alert.transAxes,
                      fontweight="bold")

    out = OUTPUT_DIR / "sentiment_dashboard.png"
    fig.savefig(out, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"  Dashboard: {out}")
    return out

# ══════════════════════════════════════════════════════════════════════
# 14. XUAT BAO CAO
# ══════════════════════════════════════════════════════════════════════
def export_reports(df: pd.DataFrame, comp_df: pd.DataFrame, alerts: list):
    # 1. Raw data
    raw_path = OUTPUT_DIR / "articles_sentiment.csv"
    df.to_csv(raw_path, index=False, encoding="utf-8-sig")

    # 2. Company comparison
    comp_path = OUTPUT_DIR / "company_comparison.csv"
    comp_df.to_csv(comp_path, index=False, encoding="utf-8-sig")

    # 3. Alert log
    alert_path = OUTPUT_DIR / "alerts.txt"
    with open(alert_path, "w", encoding="utf-8") as f:
        f.write(f"=== CANH BAO SENTIMENT — {datetime.datetime.now():%Y-%m-%d %H:%M} ===\n\n")
        if alerts:
            for al in alerts:
                f.write(al.to_str() + "\n\n")
        else:
            f.write("Khong co canh bao.\n")

    print(f"  Bao cao raw   : {raw_path}")
    print(f"  So sanh cty   : {comp_path}")
    print(f"  Alert log     : {alert_path}")
    return raw_path, comp_path, alert_path

# ══════════════════════════════════════════════════════════════════════
# 15. SCHEDULER 07:00 HANG NGAY
# ══════════════════════════════════════════════════════════════════════
def _pipeline():
    print("=" * 60)
    print(f"  Sentiment Monitor Pipeline — {datetime.datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 60)

    print("\n[1/5] Thu thap du lieu...")
    articles = collect_articles()

    print("\n[2/5] Phan tich sac thai (Lexicon + ML)...")
    df = build_dataframe(articles)
    print(f"  Phan bo: {df['sentiment'].value_counts().to_dict()}")

    print("\n[3/5] So sanh doanh nghiep theo nganh...")
    comp_df = industry_comparison(df)

    print("\n[4/5] Kiem tra canh bao dot bien...")
    alerts = check_alerts(df)
    if alerts:
        print(f"  [!!!] {len(alerts)} CANH BAO:")
        for al in alerts:
            print(f"    - {al.company}: +{al.pct_increase:.0f}% tin tieu cuc")
    else:
        print("  Khong co canh bao.")

    print("\n[5/5] Ve dashboard & xuat bao cao...")
    build_dashboard(df, comp_df, alerts)
    export_reports(df, comp_df, alerts)

    print("\n  Pipeline hoan tat!")
    return df, comp_df, alerts


def _scheduler_loop():
    print(f"[Scheduler] Khoi dong — lich trinh: {SCHEDULE_TIME} hang ngay")
    last_run = None
    while True:
        now   = datetime.datetime.now()
        today = now.date()
        hhmm  = now.strftime("%H:%M")
        if hhmm == SCHEDULE_TIME and last_run != today:
            last_run = today
            print(f"[Scheduler] {SCHEDULE_TIME} — bat dau pipeline...")
            try:
                _pipeline()
            except Exception as e:
                print(f"[Scheduler][ERROR] {e}")
        time.sleep(30)


def setup_schedule():
    t = threading.Thread(target=_scheduler_loop, daemon=True, name="SentimentScheduler")
    t.start()
    print(f"""
  +------------------------------------------------+
  |  SCHEDULER DANG CHAY NEN                      |
  |  Pipeline tu dong chay luc: {SCHEDULE_TIME}           |
  |  Doi gio: sua SCHEDULE_TIME trong script      |
  |  Ctrl+C de dung                               |
  +------------------------------------------------+
""")
    try:
        while True: time.sleep(60)
    except KeyboardInterrupt:
        print("\n[Scheduler] Da dung (Ctrl+C).")

# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    if "--schedule" in sys.argv:
        setup_schedule()
        return
    if "--collect" in sys.argv:
        articles = collect_articles()
        print(f"Thu thap {len(articles)} bai.")
        return

    df, comp_df, alerts = _pipeline()

    # Mo dashboard
    dash = OUTPUT_DIR / "sentiment_dashboard.png"
    try:
        import platform, subprocess as sp
        sys_name = platform.system()
        if sys_name == "Windows":
            os.startfile(str(dash))
        elif sys_name == "Darwin":
            sp.Popen(["open", str(dash)])
        else:
            sp.Popen(["xdg-open", str(dash)])
    except Exception:
        pass

    print(f"""
  Ket qua:
    Dashboard    : {OUTPUT_DIR}/sentiment_dashboard.png
    Raw data     : {OUTPUT_DIR}/articles_sentiment.csv
    So sanh      : {OUTPUT_DIR}/company_comparison.csv
    Alert log    : {OUTPUT_DIR}/alerts.txt

  Lenh:
    python sentiment_monitor.py --schedule   # Bat scheduler {SCHEDULE_TIME} hang ngay
    python sentiment_monitor.py --collect    # Chi thu thap du lieu
""")


if __name__ == "__main__":
    main()