# Kiến trúc dự án và hướng dẫn demo

## Luồng xử lý

```text
Kaggle dataset (10 lớp, 7.000 ảnh)
        │
        ├── seed 42, stratified 80/20 ──> train 5.600 / validation 1.400
        │                                      │
        │                                      └── chọn checkpoint tốt nhất
        │
        └── test 3.000 ảnh không nhãn ──> chỉ sinh dự đoán, không đo accuracy
                                               │
                                               v
                                   EfficientNet-B0 checkpoint
                                               │
                      Streamlit upload -> RGB/resize/normalize -> top-3
                                               │
                                  xem kết quả / tải CSV
```

## Thành phần

| Đường dẫn | Vai trò |
|---|---|
| `Huấn luyện mô hình.ipynb` | Notebook Kaggle chính được dùng cho log đã cung cấp. Các cell định nghĩa MobileNetV3 rồi EfficientNet-B0; cell train chạy theo kiến trúc được định nghĩa cuối cùng là EfficientNet-B0. |
| `training_model.ipynb` | Notebook local riêng, dùng pipeline/kiến trúc khác; không phải nguồn checkpoint mà demo này nạp. |
| `mobilenetv3_results/models/best_efficientnet_b0.pth` | Checkpoint 16.4 MB, EfficientNet-B0, 10 lớp, ảnh đầu vào 224, best epoch 5. Tên thư mục archive `mobilenetv3_results` không phản ánh đúng kiến trúc. |
| `src/predictor.py` | Nạp checkpoint an toàn, xác thực mapping nhãn, dựng EfficientNet-B0 và áp dụng preprocessing khớp notebook. |
| `app.py` | Giao diện Streamlit tải ảnh đơn/lô, hiển thị top-3 và xuất CSV. |
| `docs/efficientnet_b0_train_log.csv` | Log epoch được ghi lại từ Kaggle log người dùng cung cấp. |
| `docs/validation_metrics.csv` | Precision/recall/F1 theo từng lớp từ classification report validation. |
| `docs/test-metrics.txt` | Phân biệt metric validation với dự đoán trên test chưa nhãn. |
| `verify.py` | Kiểm tra cấu trúc báo cáo; chấp nhận trường hợp test chưa nhãn khi báo rõ lý do và nêu metric validation riêng. |

Checkpoint có trường metadata `model_name=MobileNetV3-Small`, nhưng trường đó không đáng tin: notebook gán nhầm chuỗi này trong cell lưu checkpoint. Trọng số đã được nạp strict thành công với `torchvision.models.efficientnet_b0`, còn `mobilenet_v3_small` không nạp strict được. Vì vậy app cố định EfficientNet-B0 và không dựa vào metadata tên model.

## Chạy demo trên Windows

Mở PowerShell tại gốc repo:

```powershell
python -m pip install -r requirements-app.txt
streamlit run app.py
```

Mở địa chỉ local mà Streamlit in ra, tải một hoặc nhiều ảnh PNG/JPG/WebP/BMP, xem dự đoán và bấm **Tải kết quả CSV**. Model mặc định chạy CPU nếu không có CUDA. Nếu checkpoint nằm ở nơi khác, chép nó vào `mobilenetv3_results\models\best_efficientnet_b0.pth` trước khi chạy.

Confidence là softmax của mô hình, không phải xác suất đã hiệu chuẩn. Ứng dụng phân loại toàn ảnh; nó không phát hiện vị trí hoặc số lượng vật thể. Ảnh đầu vào bị resize trực tiếp về 224×224, tương tự pipeline train/eval.

## Dữ liệu và khả năng tái lập

Notebook chính dùng Kaggle dataset paths được nêu trong `REPORT.md`, seed 42, split phân tầng theo ảnh và ghi log ở `/kaggle/working/docs/efficientnet_b0_train_log.csv`. Bản local hiện không kèm ground-truth cho 3.000 ảnh test, cũng không kèm CSV dự đoán từ Kaggle. Không được coi pseudo-label do chính model tạo ra là ground-truth để tính metric.
