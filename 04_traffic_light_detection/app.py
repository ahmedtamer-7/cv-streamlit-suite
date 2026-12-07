import cv2
import numpy as np
import streamlit as st
from PIL import Image
from ultralytics import YOLO

YOLO_WEIGHTS = "yolov8n.pt"
TRAFFIC_LIGHT_CLASS_ID = 9
MAX_IMAGE_DIM = 1280

COLOR_MAP = {
    "RED": (220, 30, 30),
    "YELLOW": (235, 190, 0),
    "GREEN": (0, 200, 70),
    "UNKNOWN": (160, 160, 160),
}


@st.cache_resource(show_spinner="Loading YOLOv8 traffic light model...")
def load_yolo_model() -> YOLO:
    # تحميل أوزان YOLOv8n المدربة على COCO مرة واحدة في الذاكرة
    return YOLO(YOLO_WEIGHTS)


def preprocess_image(uploaded_file) -> np.ndarray:
    pil_img = Image.open(uploaded_file).convert("RGB")
    if max(pil_img.size) > MAX_IMAGE_DIM:
        pil_img.thumbnail((MAX_IMAGE_DIM, MAX_IMAGE_DIM), Image.Resampling.LANCZOS)
    return np.array(pil_img)


def classify_light_state(roi_rgb: np.ndarray) -> str:
    # تجاهل المناطق الصغيرة جداً غير القابلة للتحليل اللوني الدقيق
    if roi_rgb.size == 0 or roi_rgb.shape[0] < 8 or roi_rgb.shape[1] < 8:
        return "UNKNOWN"

    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)

    # تغطية النطاقين السفلي والعلوي للون الأحمر في الفضاء اللوني HSV
    red_mask_1 = cv2.inRange(hsv, np.array([0, 80, 100]), np.array([10, 255, 255]))
    red_mask_2 = cv2.inRange(hsv, np.array([160, 80, 100]), np.array([180, 255, 255]))
    red_pixels = int(cv2.countNonZero(cv2.bitwise_or(red_mask_1, red_mask_2)))

    yellow_mask = cv2.inRange(hsv, np.array([15, 80, 100]), np.array([35, 255, 255]))
    yellow_pixels = int(cv2.countNonZero(yellow_mask))

    green_mask = cv2.inRange(hsv, np.array([40, 80, 100]), np.array([95, 255, 255]))
    green_pixels = int(cv2.countNonZero(green_mask))

    counts = {"RED": red_pixels, "YELLOW": yellow_pixels, "GREEN": green_pixels}
    dominant_state = max(counts, key=counts.get)
    total_pixels = roi_rgb.shape[0] * roi_rgb.shape[1]

    # اشتراط نسبة إضاءة دنيا لمنع التصنيف الخاطئ لهيكل الإشارة المعتم
    if counts[dominant_state] < (0.02 * total_pixels):
        return "UNKNOWN"
    return dominant_state


def run_traffic_inference(rgb_array: np.ndarray, model: YOLO, conf_threshold: float) -> tuple[np.ndarray, list[dict]]:
    annotated = rgb_array.copy()
    height, width, _ = annotated.shape
    results = model.predict(
        source=rgb_array,
        classes=[TRAFFIC_LIGHT_CLASS_ID],
        conf=conf_threshold,
        verbose=False,
    )

    records = []
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return annotated, records

    for idx, box in enumerate(boxes, start=1):
        coords = box.xyxy[0].cpu().numpy()
        x1 = max(0, int(coords[0]))
        y1 = max(0, int(coords[1]))
        x2 = min(width, int(coords[2]))
        y2 = min(height, int(coords[3]))
        conf = round(float(box.conf[0].cpu().numpy()) * 100.0, 2)

        if x2 <= x1 or y2 <= y1:
            continue

        roi = rgb_array[y1:y2, x1:x2]
        state = classify_light_state(roi)
        color = COLOR_MAP[state]

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)
        cv2.putText(
            annotated,
            f"#{idx} {state} ({conf:.1f}%)",
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
        records.append({"Signal ID": idx, "Light State": state, "Confidence (%)": conf})

    return annotated, records


def main() -> None:
    st.set_page_config(page_title="Traffic Light Detection", layout="wide")
    st.title("Traffic Light Detection System")
    st.caption(f"Detector: {YOLO_WEIGHTS} (COCO Class 9) | Color Classifier: HSV")

    model = load_yolo_model()
    conf_threshold = st.sidebar.slider("Confidence Threshold", min_value=0.10, max_value=0.90, value=0.25, step=0.05)
    uploaded_file = st.file_uploader("Upload Road Image", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        try:
            rgb_array = preprocess_image(uploaded_file)
            with st.spinner("Detecting traffic lights..."):
                annotated, records = run_traffic_inference(rgb_array, model, conf_threshold)

            col1, col2 = st.columns([3, 2])
            with col1:
                st.image(annotated, caption="Detection Output", use_container_width=True)
            with col2:
                st.subheader("Detection Summary")
                if not records:
                    st.info("No traffic lights detected at the selected confidence threshold.")
                else:
                    st.metric("Detected Traffic Lights", len(records))
                    st.dataframe(records, use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(f"Inference failed: {exc}")


if __name__ == "__main__":
    main()