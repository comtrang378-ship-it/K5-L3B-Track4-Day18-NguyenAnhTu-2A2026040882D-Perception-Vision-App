from __future__ import annotations

import csv
import io
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.predictor import ImageClassifier


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "mobilenetv3_results" / "models" / "best_efficientnet_b0.pth"


@st.cache_resource
def load_classifier(checkpoint_path: str, checkpoint_mtime: float) -> ImageClassifier:
    del checkpoint_mtime
    return ImageClassifier(Path(checkpoint_path))


def main() -> None:
    st.set_page_config(page_title="Phân loại ảnh 10 lớp", page_icon="🖼️", layout="wide")
    st.title("Phân loại ảnh 10 lớp")
    st.write(
        "Tải một hoặc nhiều ảnh lên để xem nhãn dự đoán và xác suất top-3 "
        "của mô hình EfficientNet-B0."
    )

    if not CHECKPOINT.is_file():
        st.error(
            "Không tìm thấy trọng số tại "
            f"`{CHECKPOINT.relative_to(ROOT).as_posix()}`. "
            "Hãy giải nén checkpoint vào đúng thư mục theo README.md."
        )
        st.stop()

    try:
        classifier = load_classifier(str(CHECKPOINT), CHECKPOINT.stat().st_mtime)
    except (OSError, RuntimeError, ValueError) as error:
        st.error(f"Không thể nạp checkpoint: {error}")
        st.stop()

    with st.sidebar:
        st.subheader("Mô hình")
        st.write("**Kiến trúc:** EfficientNet-B0")
        st.write(f"**Kích thước đầu vào:** {classifier.image_size} × {classifier.image_size}")
        st.write(f"**Thiết bị:** {classifier.device}")
        if isinstance(classifier.validation_accuracy, (float, int)):
            st.write(f"**Validation accuracy:** {classifier.validation_accuracy:.2%}")
        st.caption(
            "Confidence là xác suất softmax, chưa được hiệu chuẩn. "
            "Tập test 3.000 ảnh hiện chưa có nhãn."
        )

    uploads = st.file_uploader(
        "Chọn ảnh",
        type=["png", "jpg", "jpeg", "webp", "bmp"],
        accept_multiple_files=True,
    )
    if not uploads:
        st.info("Chọn ảnh để bắt đầu. Có thể tải nhiều ảnh và xuất kết quả CSV.")
        return

    rows = []
    for uploaded in uploads:
        try:
            with Image.open(io.BytesIO(uploaded.getvalue())) as source:
                image = source.convert("RGB")
        except UnidentifiedImageError:
            st.warning(f"Không đọc được ảnh `{uploaded.name}`; đã bỏ qua tệp này.")
            continue

        predictions = classifier.predict(image, top_k=3)
        best = predictions[0]
        rows.append(
            {
                "filename": uploaded.name,
                "predicted_class": best["label"],
                "confidence": best["confidence"],
            }
        )

        with st.container(border=True):
            left, right = st.columns([1, 1])
            with left:
                st.image(image, caption=uploaded.name, use_container_width=True)
            with right:
                st.subheader(best["label"].title())
                st.metric("Độ tin cậy top-1", f"{best['confidence']:.1%}")
                st.bar_chart(
                    {
                        "Lớp": [item["label"] for item in reversed(predictions)],
                        "Xác suất": [
                            item["confidence"] for item in reversed(predictions)
                        ],
                    },
                    x="Lớp",
                    y="Xác suất",
                    y_label="Xác suất softmax",
                )

    if rows:
        output = io.StringIO()
        writer = csv.DictWriter(
            output,
            fieldnames=["filename", "predicted_class", "confidence"],
        )
        writer.writeheader()
        writer.writerows(rows)
        st.download_button(
            "Tải kết quả CSV",
            data=output.getvalue().encode("utf-8-sig"),
            file_name="image_predictions.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
