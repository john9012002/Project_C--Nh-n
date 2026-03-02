import pandas as pd
import numpy as np
import os
from openpyxl import Workbook
from openpyxl.styles import Font, Color, PatternFill, Alignment

# --- 1. ĐỊNH NGHĨA ĐƯỜNG DẪN ---
INPUT_FILE = 'stock_data/VN_Stocks_Master_2020_2025.csv'
OUTPUT_FILE = 'stock_data/Financial_Summary_Report.xlsx'

def create_professional_report():
    if not os.path.exists(INPUT_FILE):
        print(f"[!] Không tìm thấy file {INPUT_FILE}. Vui lòng chạy crawl trước.")
        return

    # --- 2. ĐỌC VÀ TÍNH TOÁN DỮ LIỆU ---
    print("[*] Đang đọc dữ liệu và tính toán các chỉ số...")
    df = pd.read_csv(INPUT_FILE)
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values(['symbol', 'time'])

    # Tính lợi nhuận hàng ngày
    df['daily_return'] = df.groupby('symbol')['close'].pct_change()
    
    # Tính lợi nhuận cộng dồn (Cumulative Return)
    df['cum_return'] = df.groupby('symbol')['daily_return'].transform(lambda x: (1 + x).cumprod())

    # --- 3. TẠO BẢNG TÓM TẮT ---
    summary = df.groupby('symbol').agg({
        'daily_return': ['mean', 'std', 'min', 'max'],
        'cum_return': 'last',
        'close': 'last'
    }).reset_index()

    # Đặt lại tên cột cho chuyên nghiệp
    summary.columns = [
        'Mã CK', 
        'LN Trung bình ngày (%)', 
        'Độ biến động (Rủi ro)', 
        'Giảm sâu nhất ngày (%)', 
        'Tăng mạnh nhất ngày (%)', 
        'Tổng tăng trưởng (Lần)',
        'Giá đóng cửa cuối kỳ'
    ]

    # Chuyển các cột tỷ lệ % sang dạng dễ đọc (nhân 100)
    cols_to_pct = ['LN Trung bình ngày (%)', 'Độ biến động (Rủi ro)', 'Giảm sâu nhất ngày (%)', 'Tăng mạnh nhất ngày (%)']
    summary[cols_to_pct] = summary[cols_to_pct] * 100

    # --- 4. XUẤT FILE VÀ ĐỊNH DẠNG (STYLING) ---
    print(f"[*] Đang xuất báo cáo sang {OUTPUT_FILE}...")
    
    writer = pd.ExcelWriter(OUTPUT_FILE, engine='openpyxl')
    summary.to_excel(writer, index=False, sheet_name='Summary')
    
    # Truy cập vào sheet để định dạng
    workbook  = writer.book
    worksheet = writer.sheets['Summary']

    # Định dạng Header
    header_fill = PatternFill(start_color='1F4E78', end_color='1F4E78', fill_type='solid')
    header_font = Font(color='FFFFFF', bold=True)
    
    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal='center')

    # Định dạng màu sắc cho cột "Tổng tăng trưởng" (Cột F)
    # Nếu > 1 thì màu xanh lá (lãi), < 1 thì màu đỏ (lỗ)
    for row in range(2, len(summary) + 2):
        cell = worksheet[f'F{row}']
        if cell.value is not None:
            if cell.value > 1:
                cell.font = Font(color='00B050', bold=True) # Xanh lá
            elif cell.value < 1:
                cell.font = Font(color='FF0000', bold=True) # Đỏ

    # Tự động căn chỉnh độ rộng cột
    for col in worksheet.columns:
        max_length = 0
        column = col[0].column_letter
        for cell in col:
            try:
                if len(str(cell.value)) > max_length:
                    max_length = len(str(cell.value))
            except: pass
        worksheet.column_dimensions[column].width = max_length + 2

    writer.close()
    print(f"[✓] Báo cáo đã sẵn sàng! Kiểm tra thư mục stock_data.")

if __name__ == "__main__":
    create_professional_report()