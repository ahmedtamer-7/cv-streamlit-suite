import cv2
import numpy as np
import streamlit as st
from deepface import DeepFace
from PIL import Image

MODEL_NAME = "Facenet"
DETECTOR_BACKEND = "opencv"
DISTANCE_METRIC = "cosine"
MAX_IMAGE_DIM = 1024


@st.cache_resource(show_spinner="Loading face recognition model...")
def warmup_model() -> bool:
    # تحميل النموذج مرة واحدة في الذاكرة لمنع انهيار الخادم مع تكرار الطلبات
    DeepFace.build_model(MODEL_NAME)
    return True


def preprocess_image(uploaded_file) -> tuple[np.ndarray, np.ndarray]:
    # تحويل الصورة إلى RGB وتقليص أبعادها لحماية الذاكرة والمعالج
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    rgb_array = np.array(pil_img)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    return rgb_array, bgr_array


def draw_bounding_box(rgb_array: np.ndarray, area: dict, color: tuple[int, int, int]) -> np.ndarray:
    annotated = rgb_array.copy()
    x = max(0, int(area.get("x", 0)))
    y = max(0, int(area.get("y", 0)))
    w = int(area.get("w", 0))
    h = int(area.get("h", 0))
    if w > 0 and h > 0:
        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
    return annotated


def run_face_verification(img1_bgr: np.ndarray, img2_bgr: np.ndarray) -> dict:
    # تنفيذ المطابقة البيومترية عبر مسافة جيب التمام بين المتجهات
    return DeepFace.verify(
        img1_path=img1_bgr,
        img2_path=img2_bgr,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        distance_metric=DISTANCE_METRIC,
        enforce_detection=True,
    )


def main() -> None:
    st.set_page_config(page_title="Face Recognition Service", layout="wide")
    st.title("Face Recognition System")
    st.caption(f"Engine: DeepFace ({MODEL_NAME}) | Metric: {DISTANCE_METRIC}")

    warmup_model()

    col1, col2 = st.columns(2)
    with col1:
        ref_file = st.file_uploader("Upload Reference Image", type=["jpg", "jpeg", "png"], key="ref")
    with col2:
        target_file = st.file_uploader("Upload Query Image", type=["jpg", "jpeg", "png"], key="target")

    if ref_file is not None and target_file is not None:
        try:
            ref_rgb, ref_bgr = preprocess_image(ref_file)
            target_rgb, target_bgr = preprocess_image(target_file)

            with st.spinner("Running identity verification..."):
                result = run_face_verification(ref_bgr, target_bgr)

            verified = bool(result["verified"])
            distance = float(result["distance"])
            threshold = float(result["threshold"])
            similarity = max(0.0, min(100.0, (1.0 - distance) * 100.0))
            box_color = (0, 200, 0) if verified else (220, 30, 30)

            areas = result.get("facial_areas", {})
            ref_annotated = draw_bounding_box(ref_rgb, areas.get("img1", {}), box_color)
            target_annotated = draw_bounding_box(target_rgb, areas.get("img2", {}), box_color)

            res_col1, res_col2 = st.columns(2)
            with res_col1:
                st.image(ref_annotated, caption="Reference Face", use_container_width=True)
            with res_col2:
                st.image(target_annotated, caption="Query Face", use_container_width=True)

            m1, m2, m3 = st.columns(3)
            m1.metric("Decision", "MATCH" if verified else "NO MATCH")
            m2.metric("Similarity Score", f"{similarity:.2f}%")
            m3.metric("Cosine Distance", f"{distance:.4f} (Limit: {threshold:.4f})")

        except ValueError:
            st.error("No clear face was detected in one or both uploaded images. Upload front-facing images.")
        except Exception as exc:
            st.error(f"Verification failed due to an unexpected input error: {exc}")


if __name__ == "__main__":
    main()