import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os

# --- 1. ĐỌC DỮ LIỆU ---
file_path = 'stock_data/VN_Stocks_Master_2020_2025.csv'
if not os.path.exists(file_path):
    print(f"Lỗi: Không tìm thấy file tại {file_path}")
    exit()

df = pd.read_csv(file_path)
print("[✓] Đã đọc dữ liệu thành công!")

# --- 2. TIỀN XỬ LÝ & TÍNH TOÁN (QUAN TRỌNG) ---
df['time'] = pd.to_datetime(df['time'])
df = df.sort_values(['symbol', 'time']).reset_index(drop=True)

# BƯỚC NÀY TẠO RA CỘT 'daily_return'
print("[*] Đang tính toán các chỉ số tài chính...")
df['daily_return'] = df.groupby('symbol')['close'].pct_change()

# Tính lợi nhuận cộng dồn
df['cum_return'] = df.groupby('symbol')['daily_return'].transform(lambda x: (1 + x).cumprod()).fillna(1)

# --- 3. XUẤT ẢNH & TRỰC QUAN HÓA ---
PLOT_DIR = "plots"
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

# Kiểm tra nếu đã có cột 'daily_return' mới bắt đầu vẽ Heatmap
if 'daily_return' in df.columns:
    print("[*] Đang vẽ biểu đồ tương quan...")
    # Loại bỏ các dòng NaN để pivot không lỗi
    df_clean = df.dropna(subset=['daily_return'])
    
    pivot_df = df_clean.pivot(index='time', columns='symbol', values='daily_return')
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(pivot_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Ma trận tương quan lợi nhuận (2020-2025)')
    plt.savefig(os.path.join(PLOT_DIR, "correlation_heatmap.png"), dpi=300)
    print("[✓] Đã lưu: plots/correlation_heatmap.png")
    plt.close()
else:
    print("[!] Lỗi: Cột 'daily_return' không tồn tại. Kiểm tra lại bước tính toán!")

# Vẽ đường lợi nhuận cộng dồn (Plotly)
fig = px.line(df, x='time', y='cum_return', color='symbol', title='Tăng trưởng vốn giả định (Gốc = 1)')
fig.write_image(os.path.join(PLOT_DIR, "cumulative_return.png"))
print("[✓] Đã lưu: plots/cumulative_return.png")

print("\n--- HOÀN TẤT EDA ---")