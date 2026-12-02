# Ảnh 10 lớp — ứng dụng phân loại bằng EfficientNet-B0

## 1. Ý tưởng
Ứng dụng nhận một hoặc nhiều ảnh rồi hiển thị nhãn dự đoán cùng xác suất top-3. Nó hỗ trợ xem nhanh ảnh thuộc một trong mười lớp đã học, không định vị vật thể và không thay thế quyết định của con người. Mốc tham khảo hiện có là validation accuracy 93,79%; chưa có nhãn test để khẳng định chất lượng trên tập test.

## 2. Dữ liệu (data card)
Notebook tham chiếu dataset Kaggle `cmtrng/anhchomeo`, gồm 7.000 ảnh PNG 32×32 thuộc bird, car, cat, deer, dog, frog, horse, plane, ship và truck; mỗi lớp 700 ảnh. Seed 42 chia ngẫu nhiên phân tầng theo từng ảnh thành 5.600 train và 1.400 validation; tập `dataset_test` có 3.000 ảnh chưa nhãn. Notebook không ghi nguồn gốc sâu hơn, license, quy trình gán nhãn hay nhóm nguồn chụp, nên cần xác minh các thông tin đó trước khi chia sẻ rộng và chưa thể loại trừ ảnh tương quan giữa các split.

## 3. Model và train
Notebook huấn luyện trên Kaggle với PyTorch 2.11.0+cu130 và Tesla T4, fine-tune EfficientNet-B0 pretrained ImageNet trong 10 epoch, batch 32, AdamW learning rate 0.0001, weight decay 0.0001, ảnh resize 224×224 và augmentation lật ngang, xoay ±10° cùng ColorJitter. Checkpoint chọn theo validation accuracy, tốt nhất epoch 5 đạt 0.9379; thời gian train ghi nhận 7.99 phút. Log từng epoch ở [docs/efficientnet_b0_train_log.csv](docs/efficientnet_b0_train_log.csv). Notebook có chuỗi model_name/nhãn in ra cũ ghi MobileNetV3-Small; state dict thực tế khớp strict với EfficientNet-B0, nên app dùng kiến trúc này.

## 4. Đo trung thực
Tập test chưa có nhãn nên không thể tính accuracy, F1 hay phân tích lỗi test; Kaggle log báo đã dự đoán 3.000 ảnh nhưng tệp CSV đó không nằm trong bản tải về hiện tại. Validation Accuracy = 0.9379 (1.313/1.400), Validation Macro F1 = 0.9376 tại checkpoint epoch 5; đây là số validation, không phải test. Recall thấp nhất là dog 0.857, tiếp theo cat 0.893; xem đầy đủ [docs/validation_metrics.csv](docs/validation_metrics.csv). Cần nhãn chuẩn và lưu dự đoán theo từng ảnh để xác định các nhầm lẫn cụ thể; [docs/test-metrics.txt](docs/test-metrics.txt) ghi giới hạn và cách tái tạo phép đo validation.

## 5. App
Demo web Streamlit cho phép tải nhiều ảnh, xem ảnh đầu vào, nhãn top-1, confidence softmax, biểu đồ top-3 và tải kết quả CSV. Demo giao diện/prediction: [docs/demo.png](docs/demo.png). Chạy app bằng `streamlit run app.py`; xem thêm hướng dẫn và giới hạn trong [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## 6. Thử nghiệm thêm (tuỳ chọn)
Chưa có thí nghiệm so sánh công bằng hoặc baseline trên cùng validation được lưu thành báo cáo; không suy luận hiệu quả từ các lần train khác nhau.

## 7. Hạn chế và bước tiếp
Ảnh train chỉ 32×32 và test chưa có nhãn, nên độ chính xác triển khai ngoài phân phối chưa biết. Softmax confidence chưa được hiệu chuẩn và mô hình phân loại toàn ảnh, không phát hiện vị trí vật thể. Bước tiếp theo là xác minh license/nguồn dataset, gán nhãn test độc lập, đo confusion matrix và lưu các ca lỗi có ảnh.

## 8. Cách chạy lại
Từ gốc repo, cài dependency app, giữ checkpoint tại đường dẫn được chỉ định, rồi chạy Streamlit. Notebook train chính chạy trên Kaggle sau khi gắn đúng hai dataset tại các đường dẫn `/kaggle/input/datasets/cmtrng/anhchomeo/datasets_train_and_val` và `/kaggle/input/datasets/cmtrng/anhchomeo/dataset_test`; notebook lưu checkpoint/log dưới `/kaggle/working/models` và `/kaggle/working/docs`.

```powershell
python -m pip install -r requirements-app.txt
python -m unittest discover -s tests -p "test_predictor.py"
python verify.py
streamlit run app.py
```

App đọc `mobilenetv3_results/models/best_efficientnet_b0.pth`. Nếu chưa có checkpoint, đặt tệp tải từ Kaggle archive vào chính đường dẫn đó; không dùng `models/best_model.pth` thay thế vì đây là checkpoint từ notebook khác.
