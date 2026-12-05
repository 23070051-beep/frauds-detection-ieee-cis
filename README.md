# Cost-sensitive Fraud Detection (IEEE-CIS)

Mid-term project, môn Machine Learning. Phát hiện giao dịch thẻ gian lận và chọn mô hình + ngưỡng quyết định sao cho **tổng thiệt hại tiền của ngân hàng thấp nhất** (bỏ sót gian lận + chặn nhầm khách thật).

## Dữ liệu

- Nguồn: Kaggle, cuộc thi [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (giao dịch thương mại điện tử thật do Vesta cung cấp).
- Sau khi nối `train_transaction` + `train_identity`: 590.540 dòng, 432 feature, nhãn `isFraud` (gian lận ~3,5%).
- **Dữ liệu không đưa lên GitHub** (nặng, và điều khoản Kaggle không cho đăng lại). Lấy từ thư mục Drive chung của nhóm.

## Quy ước chung (mọi người phải theo)

- Nhãn: `isFraud` (1 = gian lận, 0 = bình thường).
- Chia tập theo thời gian (`TransactionDT`): 60% train / 20% val / 20% test. **Không tự chia lại.**
- `random_state=42`.
- Fine-tuning chỉ trên tập validation. Tập test chỉ dùng để đánh giá cuối.
- Mọi tham số tiền xử lý chỉ học từ tập train.
- Mỗi người lưu xác suất dự đoán vào `results/<ten_thuat_toan>_val.npy` và `results/<ten_thuat_toan>_test.npy`.

## Cấu trúc

```
prepare_data.py     nối 2 bảng, chia train/val/test theo thời gian  -> data/processed/
eda.py              phân tích khám phá dữ liệu                       -> reports/eda/
preprocess.py       tiền xử lý (fit trên train)                      -> data/clean/
EDA_colab.ipynb     chạy EDA trên Google Colab
results/            xác suất dự đoán của từng thuật toán
requirements.txt
```

## Cách chạy

```
pip install -r requirements.txt
python prepare_data.py     # cần data/raw/train_transaction.csv và train_identity.csv
python eda.py
python preprocess.py
```

Hoặc chạy trên Google Colab với thư mục Drive chung (xem `EDA_colab.ipynb`).

## Phân công

| Tên | Vai trò | Nhiệm vụ |
|---|---|---|
| Hải Đông (nhóm trưởng) | Chốt đề, đăng ký bảng, tải dataset, thống nhất cấu trúc thư mục và cách chia tập | Bài toán kinh doanh, lợi ích, thách thức; điều phối tiến độ; GitHub; ghép báo cáo; phần khuyến nghị |
| Tran Nam Nguyen | EDA, tiền xử lý xong và lưu thành file chuẩn cho mọi người dùng chung | Mô tả dữ liệu, EDA, tiền xử lý, feature engineering, chia train/val/test theo thời gian |
| Minh Văn | Chạy các mô hình, fine-tune | Xử lý mất cân bằng (class weight, SMOTE, undersampling) + Logistic Regression, Random Forest, XGBoost, fine-tuning |
| Nguyễn Tiến Nghĩa | Đánh giá, so sánh, hàm chi phí, SHAP | MLP, Autoencoder, fine-tuning trên validation |
| AnhNgoc Hoang | Viết báo cáo, tập thuyết trình, họp hỏi đáp thử | Metric trên test, hàm chi phí, chọn ngưỡng, bảng so sánh, SHAP |

## Thuật toán

| Thuật toán | Nhóm | Người phụ trách | File | Dữ liệu dùng |
|---|---|---|---|---|
| Logistic Regression | ML truyền thống | Minh Văn | `train_models.py` | `data/clean/*_scaled` |
| Random Forest | ML truyền thống | Minh Văn | `train_models.py` | `data/clean` (không scale) |
| XGBoost | ML truyền thống | Minh Văn | `train_models.py` | `data/clean` (không scale) |
| Decision Tree | ML truyền thống | Hải Đông | `train_decision_tree.py` | `data/clean` (không scale) |
| Naive Bayes | ML truyền thống | Tran Nam Nguyen | `train_naive_bayes.py` | `data/clean/*_scaled` |
| SVM tuyến tính (SGD) | ML truyền thống | AnhNgoc Hoang | `train_linear_svm.py` | `data/clean/*_scaled` |
| MLP | Deep learning | Nguyễn Tiến Nghĩa | `ML.ipynb` | `data/clean/*_scaled` |
| Autoencoder | Deep learning | Nguyễn Tiến Nghĩa | `ML.ipynb` | `data/clean/*_scaled` |

Các thuật toán ML truyền thống đi theo cùng một quy trình: chạy baseline với 3 chiến lược xử lý mất cân bằng (class weight, SMOTE, undersampling), chọn chiến lược tốt nhất theo AUC-ROC trên validation, fine-tune trên validation, rồi đánh giá một lần trên test. Các thuật toán bổ sung dùng chung hàm trong `extra_common.py`, kết quả lưu ở `reports/models/`. `ML.ipynb` gồm MLP và Autoencoder (`MLPClassifier`, `MLPRegressor` của scikit-learn), chọn ngưỡng theo chi phí trên validation, đánh giá trên test và SHAP cho XGBoost.

## Quy tắc làm việc với Git

- Mỗi người làm trên **nhánh riêng** (ví dụ `tv3-xgboost`), xong thì tạo Pull Request vào `main`.
- Không sửa file của người khác khi chưa báo.
- Không commit dữ liệu hay file lớn.
