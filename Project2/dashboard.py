import pandas as pd
import numpy as np
import plotly.express as px
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- 1. CẤU HÌNH ĐƯỜNG DẪN ---
# Thư mục chứa dữ liệu
DATA_DIR = 'stock_data'
# Danh sách file với đường dẫn đầy đủ
files = [
    os.path.join(DATA_DIR, 'FPT_history.csv'),
    os.path.join(DATA_DIR, 'HPG_history.csv'),
    os.path.join(DATA_DIR, 'MWG_history.csv'),
    os.path.join(DATA_DIR, 'VCB_history.csv'),
    os.path.join(DATA_DIR, 'VIC_history.csv')
]

all_data = []

print(f"[*] Đang quét dữ liệu trong thư mục: {os.path.abspath(DATA_DIR)}")

# --- 2. TẢI VÀ XỬ LÝ DỮ LIỆU ---
for f in files:
    if os.path.exists(f):
        temp_df = pd.read_csv(f)
        # Đảm bảo có cột 'symbol'
        if 'symbol' not in temp_df.columns:
            temp_df['symbol'] = os.path.basename(f).split('_')[0]
        
        temp_df['time'] = pd.to_datetime(temp_df['time'])
        all_data.append(temp_df)
        print(f"[+] Đã tải: {f}")
    else:
        print(f"[!] Không tìm thấy: {f}")

if len(all_data) == 0:
    print("\n[X] LỖI: Không tìm thấy file nào trong thư mục stock_data!")
    exit()

# Gộp dữ liệu và tạo bảng Pivot
df = pd.concat(all_data, ignore_index=True)
pivot_df = df.pivot(index='time', columns='symbol', values='close').dropna()

# Tính toán các chỉ số tài chính
normalized_df = pivot_df / pivot_df.iloc[0] # Chuẩn hóa về 1
daily_returns = pivot_df.pct_change().dropna() # Lợi nhuận hàng ngày

# Tạo thư mục xuất ảnh
PLOT_DIR = "dashboard_plots"
if not os.path.exists(PLOT_DIR):
    os.makedirs(PLOT_DIR)

# --- 3. XUẤT BIỂU ĐỒ ---
def export_dashboard_plots():
    print("\n[*] Đang tiến hành xuất biểu đồ...")

    # 1. So sánh Tăng trưởng (Line Chart)
    fig1 = px.line(normalized_df, title="So sánh Tăng trưởng 5 mã (Gốc = 1)")
    fig1.write_image(f"{PLOT_DIR}/1_growth_comparison.png")
    print(f"[✓] Đã lưu: {PLOT_DIR}/1_growth_comparison.png")

    # 2. Ma trận Tương quan (Heatmap)
    plt.figure(figsize=(10, 8))
    sns.heatmap(daily_returns.corr(), annot=True, cmap='RdYlGn', fmt=".2f", center=0)
    plt.title("Ma trận Tương quan Lợi nhuận (Correlation)")
    plt.savefig(f"{PLOT_DIR}/2_correlation_heatmap.png", dpi=300)
    plt.close()
    print(f"[✓] Đã lưu: {PLOT_DIR}/2_correlation_heatmap.png")

    # 3. Phân tích Rủi ro vs Lợi nhuận (Scatter)
    # Tính lợi nhuận và rủi ro năm hóa (252 phiên giao dịch/năm)
    stats = pd.DataFrame({
        'Risk': daily_returns.std() * np.sqrt(252) * 100,
        'Return': daily_returns.mean() * 252 * 100
    })
    fig3 = px.scatter(stats, x='Risk', y='Return', text=stats.index, size='Return',
                     title="Rủi ro vs Lợi nhuận (Annualized %)")
    fig3.write_image(f"{PLOT_DIR}/3_risk_return_analysis.png")
    print(f"[✓] Đã lưu: {PLOT_DIR}/3_risk_return_analysis.png")

    # 4. Maximum Drawdown (Area Chart)
    rolling_max = normalized_df.cummax()
    drawdown = (normalized_df - rolling_max) / rolling_max
    fig4 = px.area(drawdown, title="Mức độ sụt giảm từ đỉnh (Drawdown)")
    fig4.write_image(f"{PLOT_DIR}/4_maximum_drawdown.png")
    print(f"[✓] Đã lưu: {PLOT_DIR}/4_maximum_drawdown.png")

    print(f"\n[DONE] Tất cả ảnh đã sẵn sàng trong thư mục: {os.path.abspath(PLOT_DIR)}")

if __name__ == "__main__":
    export_dashboard_plots()