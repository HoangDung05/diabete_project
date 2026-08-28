import streamlit as st
import numpy as np
import pickle

# ==========================================
# 1. TẢI MÔ HÌNH VÀ BỘ CHUẨN HÓA (INTERNAL STATE)
# ==========================================
try:
    with open('rf_model.pkl', 'rb') as file:
        model = pickle.load(file)
    with open('scaler.pkl', 'rb') as file:
        scaler = pickle.load(file)
except FileNotFoundError:
    st.error("Không tìm thấy file mô hình (rf_model.pkl hoặc scaler.pkl). Vui lòng kiểm tra lại!")

# ==========================================
# 2. GIAO DIỆN NGƯỜI DÙNG (ENVIRONMENT / INPUT)
# ==========================================
st.title("🩺 Hệ thống Chẩn đoán Bệnh Tiểu đường")
st.markdown("Vui lòng nhập các chỉ số y tế của bệnh nhân để hệ thống đưa ra dự đoán.")

# Chia làm 2 cột cho giao diện chuyên nghiệp và gọn gàng hơn
col1, col2 = st.columns(2)

with col1:
    preg = st.number_input("Số lần mang thai (Pregnancies)", min_value=0, max_value=20, value=0)
    glucose = st.number_input("Nồng độ Glucose", min_value=0, max_value=300, value=120)
    bp = st.number_input("Huyết áp (Blood Pressure)", min_value=0, max_value=200, value=70)
    skin = st.number_input("Độ dày nếp gấp da (Skin Thickness)", min_value=0, max_value=100, value=20)

with col2:
    insulin = st.number_input("Nồng độ Insulin", min_value=0, max_value=1000, value=79)
    bmi = st.number_input("Chỉ số BMI", min_value=0.0, max_value=70.0, value=25.0, format="%.1f", step=0.1)
    dpf = st.number_input("Chức năng phả hệ (Pedigree)", min_value=0.0, max_value=3.0, value=0.5, format="%.3f")
    age = st.number_input("Tuổi (Age)", min_value=1, max_value=120, value=30)

# ==========================================
# 3. XỬ LÝ VÀ DỰ ĐOÁN (REPRESENTATION -> PREDICTION -> DECISION)
# ==========================================
if st.button("Dự đoán ngay"):
    # Bước 1: Biểu diễn thông tin đầu vào thành vector đặc trưng (Feature Vector)
    input_data = np.array([[preg, glucose, bp, skin, insulin, bmi, dpf, age]])
    
    # Bước 2: Tiền xử lý (Sử dụng lại thang đo đã học từ tập huấn luyện)
    scaled_data = scaler.transform(input_data)
    
    # Bước 3: Đưa vào mô hình truyền thống để dự đoán
    prediction = model.predict(scaled_data)
    probabilities = model.predict_proba(scaled_data) # Lấy mảng xác suất
    
    # Lấy độ tin cậy (xác suất) của lớp được dự đoán, đổi ra %
    confidence = probabilities[0][prediction[0]] * 100 
    
    # Bước 4: Chuyển đổi dự đoán thành Hành động/Quyết định (Action/Decision)
    st.markdown("---")
    st.subheader("Kết quả chẩn đoán:")
    if prediction[0] == 1:
        st.error(f"⚠️ CẢNH BÁO: Bệnh nhân CÓ NGUY CƠ cao mắc bệnh tiểu đường!")
        st.info(f"Độ tin cậy của hệ thống: **{confidence:.2f}%**")
        st.markdown("**Đề xuất:** Cần thực hiện các xét nghiệm chuyên sâu và tư vấn bác sĩ lâm sàng.")
    else:
        st.success(f"✅ AN TOÀN: Bệnh nhân hiện KHÔNG CÓ dấu hiệu mắc bệnh tiểu đường.")
        st.info(f"Độ tin cậy của hệ thống: **{confidence:.2f}%**")
        st.markdown("**Đề xuất:** Tiếp tục duy trì chế độ ăn uống và lối sống khỏe mạnh.")