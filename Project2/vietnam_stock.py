import os
import time
import pandas as pd
from datetime import datetime
from vnstock import Vnstock, Listing, Trading

# ==========================================
# 1. CẤU HÌNH HỆ THỐNG
# ==========================================
SYMBOLS = ["VCB", "HPG", "FPT", "VNM", "MWG", "VIC"] # Danh sách mã muốn lấy
START_DATE = "2020-01-01"
END_DATE = "2025-12-31"
DATA_DIR = "stock_data"  # Thư mục lưu trữ file

# Tạo thư mục nếu chưa có
if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

# ==========================================
# 2. CÁC HÀM XỬ LÝ CHÍNH
# ==========================================

def crawl_stock_history(symbol, start, end):
    """Lấy dữ liệu giá OHLCV của 1 mã"""
    try:
        # Khởi tạo object theo chuẩn vnstock mới nhất
        stock = Vnstock().stock(symbol=symbol, source="VCI")
        df = stock.quote.history(start=start, end=end, interval="1D")
        
        if df is not None and not df.empty:
            # Thêm cột ticker để dễ quản lý khi gộp file
            df['symbol'] = symbol
            return df
        return None
    except Exception as e:
        print(f"   [!] Lỗi khi crawl mã {symbol}: {e}")
        return None

def get_company_info(symbol):
    """Lấy thông tin cơ bản doanh nghiệp để làm profile"""
    try:
        stock = Vnstock().stock(symbol=symbol, source="VCI")
        return stock.company.overview()
    except:
        return None

# ==========================================
# 3. CHƯƠNG TRÌNH CHÍNH (MAIN)
# ==========================================
if __name__ == "__main__":
    print(f"{'='*50}")
    print(f"BẮT ĐẦU CRAWL DỮ LIỆU CHỨNG KHOÁN (2020-2025)")
    print(f"{'='*50}")

    all_frames = []
    
    for sym in SYMBOLS:
        print(f"[*] Đang xử lý mã: {sym}...")
        
        # 1. Crawl dữ liệu giá
        df_price = crawl_stock_history(sym, START_DATE, END_DATE)
        
        if df_price is not None:
            # 2. Lưu file riêng cho từng mã (Dễ quản lý)
            file_path = os.path.join(DATA_DIR, f"{sym}_history.csv")
            df_price.to_csv(file_path, index=False, encoding='utf-8-sig')
            
            all_frames.append(df_price)
            print(f"   [✓] Đã lưu {len(df_price)} phiên vào {file_path}")
        
        # Nghỉ ngắn để tránh bị server chặn
        time.sleep(1)

    # 3. Gộp tất cả mã vào một file tổng (Dành cho phân tích tương quan)
    if all_frames:
        final_df = pd.concat(all_frames, ignore_index=True)
        total_path = os.path.join(DATA_DIR, "VN_Stocks_Master_2020_2025.csv")
        final_df.to_csv(total_path, index=False, encoding='utf-8-sig')
        
        print(f"\n{'='*50}")
        print(f"HOÀN THÀNH!")
        print(f"Tổng số dòng: {len(final_df)}")
        print(f"File tổng đã lưu tại: {total_path}")
        print(f"{'='*50}")
    else:
        print("\n[!] Không lấy được dữ liệu. Kiểm tra lại kết nối hoặc thư viện.")