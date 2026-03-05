import streamlit as st
import pandas as pd
import joblib # Để load model đã lưu

st.title("VietNews Insight Dashboard 📈")

# 1. Load data từ output
df = pd.read_csv("./output/articles_sentiment.csv")

# 2. Bộ lọc
industry = st.sidebar.selectbox("Chọn ngành hàng", df['industry'].unique())
filtered_df = df[df['industry'] == industry]

# 3. Hiển thị biểu đồ đơn giản
st.subheader(f"Thống kê cảm xúc ngành {industry}")
st.bar_chart(filtered_df['sentiment'].value_counts())

# 4. Tính năng "Thử nghiệm Model"
st.divider()
st.subheader("Thử nghiệm dự báo tin tức mới")
user_input = st.text_area("Dán tiêu đề bài báo vào đây:")
if st.button("Dự đoán"):
    # Tại đây bạn gọi model đã load để predict
    st.write("Kết quả dự báo: **Tích cực** (Giả định)")