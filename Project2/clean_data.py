import pandas as pd

# Đọc file tổng
df = pd.read_csv('stock_data/VN_Stocks_Master_2020_2025.csv')

# 1. Chuyển định dạng ngày tháng
df['time'] = pd.to_datetime(df['time'])

# 2. Sắp xếp dữ liệu theo mã và thời gian
df = df.sort_values(['symbol', 'time'])

# 3. Kiểm tra dữ liệu thiếu
print(df.isnull().sum())