from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from transformers import pipeline

try:
    import cv2
except Exception:
    cv2 = None

MODEL_ID = "openai/clip-vit-base-patch32"
CANDIDATE_LABELS = [
    "a close-up photo of a person wearing a face mask",
    "a close-up photo of a person not wearing a face mask",
]
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading mask classification model...")
def load_inference_engine() -> tuple[Any, Any]:
    # تحميل نموذج CLIP والتحقق الآمن من سلامة حزمة OpenCV قبل تهيئة الكاشف
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID, device="cpu")
    detector = None
    if cv2 is not None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        candidate = cv2.CascadeClassifier(cascade_path)
        if not candidate.empty():
            detector = candidate
    return classifier, detector


def preprocess_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    return pil_img, np.array(pil_img)


def detect_faces(rgb_array: np.ndarray, detector: Any) -> list[tuple[int, int, int, int]]:
    if detector is None or cv2 is None or not hasattr(cv2, "cvtColor"):
        return []
    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=4,
        minSize=(40, 40),
    )
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def draw_box_with_label(
    image: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    text_y = max(0, y1 - 18)
    box_x2 = min(image.width, max(x1 + 1, x1 + len(label) * 7 + 8))
    box_y2 = min(image.height, max(text_y + 1, text_y + 16))
    draw.rectangle([x1, text_y, box_x2, box_y2], fill=color)
    draw.text((x1 + 4, text_y + 2), label, fill=(255, 255, 255))


def classify_crop(crop_pil: Image.Image, classifier: Any) -> tuple[str, float]:
    preds = classifier(crop_pil, candidate_labels=CANDIDATE_LABELS)
    top = preds[0]
    status = "MASK" if top["label"] == CANDIDATE_LABELS[0] else "NO MASK"
    return status, round(float(top["score"]) * 100.0, 2)


def run_mask_inference(
    pil_img: Image.Image,
    rgb_array: np.ndarray,
    classifier: Any,
    detector: Any,
) -> tuple[Image.Image, list[dict], bool]:
    annotated = pil_img.copy()
    height, width, _ = rgb_array.shape
    records = []
    fallback_used = False

    faces = detect_faces(rgb_array, detector)
    for idx, (x, y, w, h) in enumerate(faces, start=1):
        # توسيع طفيف للإطار لضمان شمول منطقة الذقن والكمامة بالكامل
        pad_x = int(w * 0.1)
        pad_y = int(h * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(width, x + w + pad_x)
        y2 = min(height, y + h + pad_y)

        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = Image.fromarray(rgb_array[y1:y2, x1:x2])
        status, score = classify_crop(face_crop, classifier)
        color = (0, 200, 0) if status == "MASK" else (220, 30, 30)

        draw_box_with_label(annotated, (x1, y1, x2, y2), f"#{idx} {status} ({score:.1f}%)", color)
        records.append({"Face ID": idx, "Status": status, "Confidence (%)": score})

    if not records:
        # مسار احتياطي إلزامي لتصنيف الإطار الكامل عند غياب المربع
        fallback_used = True
        status, score = classify_crop(pil_img, classifier)
        records.append({"Face ID": 1, "Status": status, "Confidence (%)": score})

    return annotated, records, fallback_used


def main() -> None:
    st.set_page_config(page_title="Face Mask Detection", layout="wide")
    st.title("Face Mask Detection System")
    st.caption(f"Classifier: {MODEL_ID}")

    classifier, detector = load_inference_engine()
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            pil_img, rgb_array = preprocess_image(uploaded_file)
            with st.spinner("Evaluating mask compliance..."):
                annotated, records, fallback_used = run_mask_inference(
                    pil_img, rgb_array, classifier, detector
                )

            if fallback_used:
                st.info("Classification executed on the full frame.")

            mask_count = sum(1 for r in records if r["Status"] == "MASK")
            no_mask_count = len(records) - mask_count

            m1, m2, m3 = st.columns(3)
            m1.metric("Total Faces", len(records))
            m2.metric("Mask", mask_count)
            m3.metric("No Mask", no_mask_count)

            col1, col2 = st.columns([3, 2])
            with col1:
                st.image(annotated, caption="Detection Output")
            with col2:
                st.subheader("Compliance Report")
                st.dataframe(records, hide_index=True)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")


if __name__ == "__main__":
    main()
