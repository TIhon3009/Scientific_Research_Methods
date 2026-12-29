# **Dự báo nhóm nợ ngủ từ thói quen sinh hoạt và sử dụng thiết bị số**

## **Mục tiêu và giới hạn**

Dự án phân tích bộ dữ liệu về thói quen dùng điện thoại trước khi ngủ và so sánh khả năng phân loại `sleep_debt_category` từ ba nhóm đặc trưng chính cùng một phép thử ablation. Dự án không dùng ID, thời lượng/chất lượng giấc ngủ, số lần báo thức, điểm mệt mỏi hay chính nhãn làm đầu vào vì chúng có thể là thành phần hoặc đại diện gần của nhãn. Đây là bài tập phân tích trên **dữ liệu mô phỏng**, không phải nghiên cứu trên mẫu người thật, công cụ chẩn đoán hay bằng chứng về quan hệ nhân quả.

Trang Kaggle mô tả dữ liệu là telemetry lối sống cắt ngang được tạo bằng mô phỏng; bộ dữ liệu có cả mục tiêu `next_day_fatigue_score` và nhãn phân loại `sleep_debt_category`. Phần mô tả Collection Methodology nói độ sáng màn hình và bộ lọc ánh sáng xanh được dùng để mô phỏng ức chế melatonin, còn thể loại ứng dụng được gán trọng số kích thích; sau đó mô phỏng suy giảm kiến trúc giấc ngủ và thêm nhiễu. Đây là bằng chứng rằng các biến độ sáng, bộ lọc và ứng dụng liên hệ trực tiếp với cơ chế sinh dữ liệu, nhưng vẫn chưa cho biết chính xác quy tắc gán `sleep_debt_category`.

Hai notebook Kaggle tham khảo chỉ đọc nhãn có sẵn, không tạo hay giải thích công thức nhãn. Một notebook đưa nhiều chỉ số giấc ngủ/mệt mỏi vào mô hình; notebook còn lại dùng `sleep_latency_min` và mã hóa biến phân loại trước khi chia tập. Dự án loại các chỉ số giấc ngủ/mệt mỏi khỏi đầu vào và chỉ fit tiền xử lý trong pipeline. Kết quả vẫn chỉ mô tả khả năng phân biệt nhãn mô phỏng, không chứng minh khả năng dự báo nợ ngủ ngoài thực tế. Bài tập này chọn phân loại `sleep_debt_category`, khác với câu hỏi gợi ý trên Kaggle về hồi quy điểm mệt mỏi.

## **Nguồn và giấy phép dữ liệu**

- Tên: Sleep Debt & Screen Time: Late Night Phone Habits
- Tác giả: Samar Talwar
- Nguồn: [Kaggle](https://www.kaggle.com/datasets/samartalwar/sleep-debt-and-screen-time-late-night-phone-habits)
- Giấy phép được trang Kaggle ghi nhận: **CC BY-SA 4.0**
- Tệp CSV dùng trong notebook: `data/screentime_to_sleep_debt.csv` (8.500 dòng, 18 cột)

## **Cấu trúc thư mục**

```text
assets/     Hình ảnh dùng cho báo cáo
chapters/   Nội dung báo cáo LaTeX
data/       Bộ dữ liệu CSV và bảng Excel tham khảo
docs/       Bản PDF của báo cáo và slide
eda/        Biểu đồ do notebook EDA tạo ra
exp/        Mã Python cho cross-validation, mô hình và đánh giá
results/    Bảng kết quả và confusion matrix
src/        Notebook EDA và notebook mô hình
test/       Các kiểm thử tự động bằng pytest
```

## **Môi trường và cách chạy**

Môi trường đã kiểm tra: **Python 3.13.7 trên Windows**. Các gói trong `requirements.txt` được khóa theo phiên bản đã sử dụng để tái lập phân tích.

Từ thư mục gốc dự án, tạo môi trường ảo và cài phụ thuộc:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Mở thư mục này trong VS Code, cài phần mở rộng Python và Jupyter, sau đó chọn kernel từ `.venv`. Chạy lần lượt:

1. [`src/eda.ipynb`](src/eda.ipynb) để phân tích dữ liệu và tạo các biểu đồ trong `eda/`.
2. [`src/main.ipynb`](src/main.ipynb) để chọn mô hình, đánh giá holdout và tạo các tệp trong `results/`.

Các notebook tự tìm thư mục gốc dựa trên vị trí tệp dữ liệu, vì vậy vẫn có thể chạy từ thư mục `src/`.

## **Thiết kế đánh giá mô hình**

- Chia dữ liệu một lần theo lớp: 80% train và 20% holdout test, `random_state=42`.
- So sánh 3 nhóm đặc trưng chính và 1 nhóm ablation bỏ độ sáng/bộ lọc/thể loại ứng dụng được nêu trực tiếp trong cơ chế mô phỏng; thử 3 mô hình (Logistic Regression, Decision Tree, Random Forest) bằng **Stratified 5-fold cross-validation chỉ trên tập train**.
- Pipeline điền giá trị thiếu, chuẩn hóa và mã hóa được fit bên trong từng fold; fold validation không tham gia fit tiền xử lý.
- Có `DummyClassifier(strategy="prior")` làm baseline. Chọn trong 12 tổ hợp đặc trưng/mô hình theo Accuracy trung bình của 5 fold; nếu hòa, ưu tiên độ lệch chuẩn Accuracy thấp hơn. Mô hình không dùng trọng số lớp để ưu tiên tỷ lệ dự đoán đúng tổng thể.
- Sau khi chọn tổ hợp, dò một lưới siêu tham số nhỏ bằng Stratified 3-fold CV chỉ trên tập train; tham số tốt nhất được fit lại trên toàn bộ train. Holdout không tham gia chọn mô hình hay tham số.
- Đánh giá mô hình đã fit và `DummyClassifier` trên cùng holdout. Báo cáo precision, recall, F1 theo lớp, confusion matrix, Macro-F1, MAE theo thứ tự lớp và quadratic weighted kappa.
- Tính khoảng tin cậy 95% bằng bootstrap phân tầng theo lớp cho Macro-F1 và precision/recall từng lớp. Khoảng này có điều kiện trên tỷ lệ lớp trong holdout, không thay thế kiểm định trên dữ liệu độc lập.
- Không điều chỉnh siêu tham số bằng holdout. Nếu thay đổi nhóm đặc trưng sau khi xem kết quả holdout, cần một tập kiểm tra mới để đánh giá không thiên lệch.

Accuracy là tiêu chí tối ưu chính vì mục tiêu là tăng tỷ lệ dự đoán đúng nhãn tổng thể. Do các lớp không cân bằng, vẫn cần xem Macro-F1, precision/recall từng lớp và confusion matrix để nhận biết nếu Accuracy tăng bằng cách bỏ sót lớp ít mẫu, đặc biệt `Severe Sleep Debt`.

Notebook mô hình tạo các tệp trong `results/`:

- `ket_qua_thuc_nghiem.csv`: trung bình và độ lệch chuẩn của các chỉ số CV cho 12 ứng viên và baseline.
- `ket_qua_test_final.csv`: chỉ số tổng thể của mô hình được chọn và baseline trên holdout, kèm điểm CV dùng dò siêu tham số, siêu tham số tốt nhất, khoảng tin cậy và chỉ số có xét thứ tự lớp.
- `ket_qua_test_theo_lop.csv`: precision, recall, F1, support và khoảng tin cậy theo lớp cho mô hình được chọn và baseline trên holdout.
- `ma_tran_nham_lan_holdout.png`: confusion matrix của mô hình được chọn và baseline.

Notebook EDA dùng toàn bộ dữ liệu cho mô tả và trực quan hóa, đồng thời hiển thị bảng kiểm toán đặc trưng đầu vào. Các phân tích theo nhãn chỉ mang tính mô tả, chứ không xác nhận công thức nhãn hay quan hệ nhân quả. CSV trong `results/` hiện phản ánh pipeline mới, nhưng holdout đã được xem trong vòng phát triển trước đó nên kết quả này chỉ là kiểm tra tái lập, không phải đánh giá độc lập. Mọi vòng điều chỉnh tiếp theo cần một holdout mới hoặc dữ liệu độc lập.

Không thể khắc phục bằng code việc thiếu tài liệu định nghĩa nhãn hoặc thiếu dữ liệu thật/độc lập. Trước khi diễn giải điểm số như khả năng dự báo, cần xác minh quy tắc tạo nhãn với tác giả dữ liệu và đánh giá trên một mẫu độc lập.

## **Kiểm thử**

```powershell
python -m pytest -q
```

Các bài kiểm thử dùng dữ liệu tổng hợp nhỏ để kiểm tra cấu hình nhóm đặc trưng, loại trừ ID/chỉ số có nguy cơ rò rỉ, cross-validation, baseline, chỉ số thứ tự lớp và bootstrap; không tải dữ liệu từ Kaggle.
