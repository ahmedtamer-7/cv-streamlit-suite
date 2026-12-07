import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

MODEL_ID = "trpakov/vit-face-expression"
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading emotion classification model...")
def load_inference_engine():
    # إجبار التشغيل على المعالج المركزي وتثبيت كاشف الوجوه في الذاكرة
    classifier = pipeline("image-classification", model=MODEL_ID, device=-1)
    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1,
        min_detection_confidence=0.5,
    )
    return classifier, detector


def preprocess_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    return pil_img, np.array(pil_img)


def run_emotion_inference(pil_img: Image.Image, rgb_array: np.ndarray, classifier, detector) -> tuple[np.ndarray, list[dict], bool]:
    annotated = rgb_array.copy()
    height, width, _ = annotated.shape
    detection_results = detector.process(rgb_array)
    records = []
    fallback_used = False

    if not detection_results.detections:
        # مسار احتياطي إذا كانت الصورة مقصوصة مسبقاً على الوجه فقط
        fallback_used = True
        preds = classifier(pil_img, top_k=7)
        top_pred = preds[0]
        records.append({
            "face_id": 1,
            "emotion": top_pred["label"],
            "confidence": round(float(top_pred["score"]) * 100.0, 2),
            "distribution": {p["label"]: round(float(p["score"]) * 100.0, 2) for p in preds},
        })
        return annotated, records, fallback_used

    for idx, det in enumerate(detection_results.detections, start=1):
        bbox = det.location_data.relative_bounding_box
        x1 = max(0, int(bbox.xmin * width))
        y1 = max(0, int(bbox.ymin * height))
        x2 = min(width, int((bbox.xmin + bbox.width) * width))
        y2 = min(height, int((bbox.ymin + bbox.height) * height))

        # تجاهل المربعات الفارغة أو المتداخلة خارج حدود الصورة
        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = Image.fromarray(rgb_array[y1:y2, x1:x2])
        preds = classifier(face_crop, top_k=7)
        top_pred = preds[0]
        label = top_pred["label"]
        score = float(top_pred["score"]) * 100.0

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 140, 255), 3)
        cv2.putText(
            annotated,
            f"#{idx} {label}: {score:.1f}%",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 140, 255),
            2,
        )

        records.append({
            "face_id": idx,
            "emotion": label,
            "confidence": round(score, 2),
            "distribution": {p["label"]: round(float(p["score"]) * 100.0, 2) for p in preds},
        })

    return annotated, records, fallback_used


def main() -> None:
    st.set_page_config(page_title="Human Emotion Recognition", layout="wide")
    st.title("Human Emotion Recognition System")
    st.caption(f"Detector: MediaPipe FaceDetection | Classifier: {MODEL_ID}")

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
                st.warning("No bounding box localized; classification executed on the full image.")

            col1, col2 = st.columns([3, 2])
            with col1:
                st.image(annotated, caption="Annotated Output", use_container_width=True)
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