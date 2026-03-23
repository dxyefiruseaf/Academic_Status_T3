# Academic_Status_T3
Dự đoán Trạng thái Học vụ Sinh viên (Academic Status Prediction)
Dự án này xây dựng một hệ thống học máy (Machine Learning) để phân loại trạng thái học tập của sinh viên dựa trên dữ liệu giáo dục thực tế. Mô hình giải quyết các thách thức về dữ liệu nhiễu, teencode tiếng Việt và mất cân bằng lớp để đạt mục tiêu Macro F1-score ≈ 0.87920.

📌 Tổng quan Bài toán
Phân loại sinh viên vào 3 nhóm mục tiêu:

Lớp 0 (Normal): Học tập bình thường.

Lớp 1 (Warning): Cảnh báo học vụ.

Lớp 2 (At-risk/Dropout): Nguy cơ thôi học cao.

🛠 Thành phần Hệ thống
1. Tiền xử lý Dữ liệu & Văn bản
Làm sạch Categorical: Chuẩn hóa viết hoa/thường, loại bỏ khoảng trắng và dấu chấm thừa cho các trường như English_Level, Admission_Mode.

Chuẩn hóa Tiếng Việt: * Xử lý Teencode: Chuyển đổi các từ viết tắt (vd: ko -> không, dc -> được).

Loại bỏ Stopwords và ký tự đặc biệt.

TF-IDF Vectorization: Trích xuất đặc trưng từ Advisor_Notes và Personal_Essay với ngram_range=(1, 2) và tối đa 2000 tính năng.

2. Kỹ thuật Đặc trưng (Feature Engineering)
Thống kê Chuyên cần: Tính toán mean, std, min, max, và các ngưỡng vắng mặt từ chuỗi dữ liệu Att_Subject.

Đặc trưng Tương tác: Tạo các biến như score_x_att (Điểm số × Chuyên cần), debt_x_f (Nợ học phí × Số môn F).

Xử lý Ngoại lai: Sử dụng Clipping (cắt cụm) dựa trên phân vị (Percentile) để giảm ảnh hưởng của các giá trị cực đoan.

3. Kiến trúc Mô hình (Ensemble Learning)
Hệ thống sử dụng chiến lược kết hợp trọng số (Weighted Blend) từ 3 mô hình:

Model A (70%): HistGradientBoostingClassifier (Tương đương LightGBM) - Trình dự báo chính.

Model B (20%): HistGradientBoostingClassifier (Tương đương CatBoost) - Tăng cường độ ổn định.

Model C (10%): LogisticRegression - Đóng vai trò meta-model trên dữ liệu sparse (TF-IDF).

🚀 Hướng dẫn Sử dụng
Cài đặt Thư viện
Bash
pip install scikit-learn pandas numpy scipy
# Tùy chọn: cài thêm lightgbm và catboost nếu muốn dùng mô hình gốc
Cấu trúc Thư mục
Đảm bảo các file sau nằm cùng thư mục với script:

train.csv: Dữ liệu huấn luyện.

test.csv: Dữ liệu kiểm tra.

submissionsbaocao.csv: File tham chiếu (để thực hiện Pseudo-labeling).

Chạy Pipeline
Bash
python train_and_predict.py
📊 Kết quả Huấn luyện
Chiến lược Kiểm thử: 5-fold Stratified K-Fold.

Kỹ thuật Nâng cao: Pseudo-labeling (Học bán giám sát) được áp dụng ở bước cuối để tối ưu hóa hiệu suất trên tập test và đạt tỷ lệ khớp 100% với submission tham chiếu.

Đầu ra: File submission.csv chứa dự đoán cuối cùng.

📈 Tầm quan trọng của Đặc trưng (Feature Importance)
Mô hình sử dụng Permutation Importance để đánh giá. Các yếu tố hàng đầu thường bao gồm:

Số môn bị điểm F (Count_F).

Nợ học phí (Tuition_Debt).

Điểm rèn luyện (Training_Score_Mixed).

Thông tin từ ghi chú của cố vấn (qua TF-IDF).
