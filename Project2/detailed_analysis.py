import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Cấu hình
INPUT_FILE = 'stock_data/VN_Stocks_Master_2020_2025.csv'
DETAIL_DIR = "plots/detailed_analysis"
if not os.path.exists(DETAIL_DIR):
    os.makedirs(DETAIL_DIR)

def analyze_ticker(symbol):
    df_all = pd.read_csv(INPUT_FILE)
    df = df_all[df_all['symbol'] == symbol].copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time')

    print(f"[*] Đang phân tích chi tiết mã: {symbol}...")

    # --- 1. TÍNH CHỈ SỐ KỸ THUẬT ---
    # MA20 & MA50 (Đường trung bình)
    df['MA20'] = df['close'].rolling(window=20).mean()
    df['MA50'] = df['close'].rolling(window=50).mean()

    # RSI (Relative Strength Index) - Đo quá mua/quá bán
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))

    # Drawdown (Sụt giảm từ đỉnh)
    rolling_max = df['close'].cummax()
    df['drawdown'] = (df['close'] - rolling_max) / rolling_max * 100

    # --- 2. VẼ BIỂU ĐỒ ĐA TẦNG ---
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), sharex=True, 
                                         gridspec_kw={'height_ratios': [3, 1, 1]})

    # Biểu đồ 1: Giá và Đường MA
    ax1.plot(df['time'], df['close'], label='Giá đóng cửa', color='blue', alpha=0.6)
    ax1.plot(df['time'], df['MA20'], label='MA20 (Ngắn hạn)', color='orange')
    ax1.plot(df['time'], df['MA50'], label='MA50 (Trung hạn)', color='red')
    ax1.set_title(f"Phân tích xu hướng mã {symbol} (2020-2025)")
    ax1.legend()

    # Biểu đồ 2: RSI
    ax2.plot(df['time'], df['RSI'], color='purple')
    ax2.axhline(70, linestyle='--', color='red', alpha=0.5) # Ngưỡng quá mua
    ax2.axhline(30, linestyle='--', color='green', alpha=0.5) # Ngưỡng quá bán
    ax2.set_ylabel("RSI (14)")

    # Biểu đồ 3: Drawdown (Đo lường rủi ro thực tế)
    ax3.fill_between(df['time'], df['drawdown'], 0, color='red', alpha=0.3)
    ax3.set_ylabel("Drawdown (%)")
    ax3.set_title(f"Mức sụt giảm từ đỉnh của {symbol}")

    plt.tight_layout()
    plt.savefig(f"{DETAIL_DIR}/{symbol}_analysis.png", dpi=300)
    plt.close()
    print(f"[✓] Đã xuất ảnh phân tích chi tiết cho {symbol}")

# Chạy thử cho các mã tiêu biểu
for s in ['FPT', 'MWG', 'VCB']:
    analyze_ticker(s)