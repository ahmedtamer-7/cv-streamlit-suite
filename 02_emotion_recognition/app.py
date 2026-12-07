from typing import Any

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw
from transformers import pipeline

try:
    import cv2
except Exception:
    cv2 = None

MODEL_ID = "trpakov/vit-face-expression"
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading emotion classification model...")
def load_inference_engine() -> tuple[Any, Any]:
    # تحميل النموذج على المعالج المركزي والتحقق الآمن من سلامة حزمة OpenCV قبل استخدامها
    classifier = pipeline("image-classification", model=MODEL_ID, device="cpu")
    detector = None
    if cv2 is not None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        candidate = cv2.CascadeClassifier(cascade_path)
        if not candidate.empty():
            detector = candidate
    return classifier, detector


def preprocess_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    # تقليص أبعاد الصورة لحماية الذاكرة العشوائية في الخادم السحابي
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
        minNeighbors=5,
        minSize=(40, 40),
    )
    return [(int(x), int(y), int(w), int(h)) for (x, y, w, h) in faces]


def draw_box_with_label(
    image: Image.Image,
    box: tuple[int, int, int, int],
    label: str,
    color: tuple[int, int, int],
) -> None:
    # الرسم عبر Pillow بدلاً من OpenCV لتفادي الأعطال الرسومية على خوادم لينكس
    draw = ImageDraw.Draw(image)
    x1, y1, x2, y2 = box
    draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    text_y = max(0, y1 - 18)
    box_x2 = min(image.width, max(x1 + 1, x1 + len(label) * 7 + 8))
    box_y2 = min(image.height, max(text_y + 1, text_y + 16))
    draw.rectangle([x1, text_y, box_x2, box_y2], fill=color)
    draw.text((x1 + 4, text_y + 2), label, fill=(255, 255, 255))


def classify_face_image(face_pil: Image.Image, classifier: Any, face_id: int) -> dict:
    preds = classifier(face_pil, top_k=7)
    top_pred = preds[0]
    return {
        "face_id": face_id,
        "emotion": top_pred["label"],
        "confidence": round(float(top_pred["score"]) * 100.0, 2),
        "distribution": {p["label"]: round(float(p["score"]) * 100.0, 2) for p in preds},
    }


def run_emotion_inference(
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
        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = Image.fromarray(rgb_array[y1:y2, x1:x2])
        rec = classify_face_image(face_crop, classifier, idx)
        records.append(rec)

        draw_box_with_label(
            annotated,
            (x1, y1, x2, y2),
            f"#{idx} {rec['emotion']} ({rec['confidence']:.1f}%)",
            (0, 140, 255),
        )

    if not records:
        # مسار احتياطي إلزامي يضمن استمرار التصنيف عند غياب كاشف الوجوه أو الصور المقصوصة
        fallback_used = True
        records.append(classify_face_image(pil_img, classifier, 1))

    return annotated, records, fallback_used


def main() -> None:
    st.set_page_config(page_title="Human Emotion Recognition", layout="wide")
    st.title("Human Emotion Recognition System")
    st.caption(f"Classifier: {MODEL_ID}")

    classifier, detector = load_inference_engine()
    uploaded_file = st.file_uploader("Upload Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            pil_img, rgb_array = preprocess_image(uploaded_file)
            with st.spinner("Analyzing facial expressions..."):
                annotated, records, fallback_used = run_emotion_inference(
                    pil_img, rgb_array, classifier, detector
                )

            if fallback_used:
                st.info("Classification executed on the full image.")

            col1, col2 = st.columns([3, 2])
            with col1:
                st.image(annotated, caption="Annotated Output")
            with col2:
                st.subheader("Detected Emotions")
                for rec in records:
                    st.metric(
                        label=f"Face #{rec['face_id']} Dominant Emotion",
                        value=rec["emotion"].upper(),
                        delta=f"{rec['confidence']:.2f}% confidence",
                    )
                    st.bar_chart(rec["distribution"])
        except Exception as exc:
            st.error(f"Inference failed: {exc}")


if __name__ == "__main__":
    main()
