import cv2
import numpy as np
import streamlit as st
from PIL import Image
from transformers import pipeline

MODEL_ID = "openai/clip-vit-base-patch32"
CANDIDATE_LABELS = [
    "a close-up photo of a person wearing a face mask",
    "a close-up photo of a person not wearing a face mask",
]
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading mask classification model...")
def load_inference_engine():
    # تحميل نموذج CLIP على المعالج المركزي مع كاشف الوجوه المدمج في OpenCV
    classifier = pipeline("zero-shot-image-classification", model=MODEL_ID, device="cpu")
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(cascade_path)
    return classifier, detector


def preprocess_image(uploaded_file) -> tuple[Image.Image, np.ndarray]:
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    return pil_img, np.array(pil_img)


def classify_crop(crop_pil: Image.Image, classifier) -> tuple[str, float]:
    preds = classifier(crop_pil, candidate_labels=CANDIDATE_LABELS)
    top = preds[0]
    status = "MASK" if top["label"] == CANDIDATE_LABELS[0] else "NO MASK"
    return status, round(float(top["score"]) * 100.0, 2)


def run_mask_inference(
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
            minNeighbors=4,
            minSize=(40, 40),
        )

    for idx, (x, y, w, h) in enumerate(faces, start=1):
        # توسيع طفيف للإطار لضمان شمول منطقة الذقن والكمامة داخل القص
        pad_x = int(w * 0.1)
        pad_y = int(h * 0.15)
        x1 = max(0, int(x) - pad_x)
        y1 = max(0, int(y) - pad_y)
        x2 = min(width, int(x + w) + pad_x)
        y2 = min(height, int(y + h) + pad_y)

        if x2 <= x1 or y2 <= y1:
            continue

        face_crop = Image.fromarray(rgb_array[y1:y2, x1:x2])
        status, score = classify_crop(face_crop, classifier)
        color = (0, 200, 0) if status == "MASK" else (220, 30, 30)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated,
            f"#{idx} {status} ({score:.1f}%)",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        records.append({"Face ID": idx, "Status": status, "Confidence (%)": score})

    if not records:
        # مسار احتياطي إلزامي لأن تغطية الوجه بالكمامة قد تمنع كاشف Haar من رصد الإطار
        fallback_used = True
        status, score = classify_crop(pil_img, classifier)
        records.append({"Face ID": 1, "Status": status, "Confidence (%)": score})

    return annotated, records, fallback_used


def main() -> None:
    st.set_page_config(page_title="Face Mask Detection", layout="wide")
    st.title("Face Mask Detection System")
    st.caption(f"Detector: OpenCV Haar Cascade | Classifier: {MODEL_ID}")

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
                st.warning("No face bounding box localized; classification executed on the full frame.")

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
