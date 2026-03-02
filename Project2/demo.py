from vnstock import Vnstock # Import từ vnstock thay vì vnstock3
import pandas as pd
import time

# Khởi tạo
vns = Vnstock()

symbols = ['VCB', 'HPG', 'FPT', 'VNM']
all_data = []

for ticker in symbols:
    print(f"Đang tải dữ liệu mã: {ticker}...")
    try:
        # Cấu trúc mới: vns.stock.historical_data
        df = vns.stock.historical_data(
            symbol=ticker, 
            start='2020-01-01', 
            end='2025-12-31', 
            resolution='1D'
        )
        
        if df is not None and not df.empty:
            df['ticker'] = ticker
            all_data.append(df)
            print(f"-> Lấy thành công {len(df)} dòng.")
        
        time.sleep(1) # Tránh bị chặn IP
    except Exception as e:
        print(f"-> Lỗi với mã {ticker}: {e}")

if all_data:
    final_df = pd.concat(all_data, ignore_index=True)
    final_df.to_csv('vn_stocks_2020_2025.csv', index=False)
    print("\n--- XUẤT FILE CSV THÀNH CÔNG ---")
    print(final_df.tail()) # Xem thử những dòng cuối của năm 2025
else:
    print("Không lấy được dữ liệu. Hãy kiểm tra kết nối mạng.")