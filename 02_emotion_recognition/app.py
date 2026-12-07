import cv2
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

MODEL_ID = "trpakov/vit-face-expression"
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading emotion classification model...")
def load_inference_engine():
    # تحميل نموذج التصنيف على المعالج المركزي مع كاشف الوجوه المدمج في OpenCV
    classifier = pipeline("image-classification", model=MODEL_ID, device="cpu")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    return classifier, detector


def preprocess_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    # تقليص أبعاد الصورة لحماية الذاكرة العشوائية للخادم السحابي
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    return pil_img, np.array(pil_img)


def classify_face_image(face_pil: Image.Image, classifier, face_id: int) -> dict:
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
    classifier,
    detector: cv2.CascadeClassifier,
) -> tuple[np.ndarray, list[dict], bool]:
    annotated = rgb_array.copy()
    height, width, _ = annotated.shape
    records = []
    fallback_used = False

    faces = ()
    if not detector.empty():
        gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
        faces = detector.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(40, 40),
        )

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        x1 = max(0, int(x))
        y1 = max(0, int(y))
        x2 = min(width, int(x + w))
        y2 = min(height, int(y + h))

        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = Image.fromarray(rgb_array[y1:y2, x1:x2])
        rec = classify_face_image(face_crop, classifier, idx)
        records.append(rec)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 140, 255), 3)
        cv2.putText(
            annotated,
            f"#{idx} {rec['emotion']}: {rec['confidence']:.1f}%",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 140, 255),
            2,
        )

    if not records:
        # مسار احتياطي لتصنيف الصورة كاملة عند عدم رصد وجه أمامي صريح
        fallback_used = True
        records.append(classify_face_image(pil_img, classifier, 1))

    return annotated, records, fallback_used


def main() -> None:
    st.set_page_config(page_title="Human Emotion Recognition", layout="wide")
    st.title("Human Emotion Recognition System")
    st.caption(f"Detector: OpenCV Haar Cascade | Classifier: {MODEL_ID}")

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
                st.warning("No frontal face bounding box detected; classification executed on the full image.")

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
