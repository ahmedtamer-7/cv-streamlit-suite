import os
import shutil
import sys
import tempfile

# ضمان قدرة العمليات الفرعية في وضع spawn على استيراد engine من نفس المجلد
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

import cv2
import matplotlib
import numpy as np
import streamlit as st

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from engine import (
    DEMO_LINE_A,
    DEMO_LINE_B,
    PX_PER_M,
    RunConfig,
    make_video,
    run_camera,
    speedup_test,
)


def compute_catch_rate(res: dict, has_truth: bool) -> float:
    if has_truth:
        denom = max(1, int(res.get("true_violations", 0)))
        return 100.0 * float(res.get("true_caught", 0)) / denom
    denom = max(1, int(res.get("violations", 0)))
    return 100.0 * float(res.get("caught", 0)) / denom


def build_comparison_figure(seq: dict, par: dict, has_truth: bool, speedup: float | None):
    items = [
        ("Violations Caught (%)", [compute_catch_rate(seq, has_truth), compute_catch_rate(par, has_truth)]),
        ("Camera Loop Speed (FPS)", [seq["fps"], par["fps"]]),
    ]
    if speedup is not None:
        items.append(("Evidence Speedup (x)", [1.0, speedup]))

    fig, axes = plt.subplots(1, len(items), figsize=(4.5 * len(items), 3.6))
    for ax, (title, vals) in zip(np.atleast_1d(axes), items):
        bars = ax.bar(["Sequential", "Parallel"], vals, color=["#E07B39", "#3A7CA5"])
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    plt.tight_layout()
    return fig


def preview_calibration_frame(video_path: str, line_a: int, line_b: int) -> tuple[np.ndarray | None, int]:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None, 1280

    h, w = frame.shape[:2]
    preview = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cv2.line(preview, (line_a, 0), (line_a, h), (0, 220, 255), 3)
    cv2.line(preview, (line_b, 0), (line_b, h), (255, 80, 80), 3)
    cv2.putText(preview, f"Line A ({line_a}px)", (max(10, line_a + 8), 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
    cv2.putText(preview, f"Line B ({line_b}px)", (max(10, line_b + 8), 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 80, 80), 2)
    return preview, w


def cleanup_previous_run() -> None:
    # تنظيف ملفات التشغيل السابق من نفس الجلسة لمنع تراكم المساحة على القرص
    prev_dir = st.session_state.get("run_out_dir")
    if prev_dir and os.path.exists(prev_dir):
        shutil.rmtree(prev_dir, ignore_errors=True)
        st.session_state["run_out_dir"] = None


def main() -> None:
    st.set_page_config(page_title="Parallel Speed Camera Benchmark", layout="wide")
    st.title("Parallel Speed Camera Benchmark")
    st.caption("Sequential vs. ProcessPoolExecutor Violation Processing Pipeline")

    cpu_cores = os.cpu_count() or 2
    max_workers = max(2, min(8, cpu_cores))

    with st.sidebar:
        st.header("Pipeline Configuration")
        source_mode = st.radio("Video Source", ["Synthetic Demo", "Upload Video"])
        speed_limit = st.slider("Speed Limit (km/h)", min_value=40, max_value=140, value=80, step=5)
        workers = st.slider("Worker Processes", min_value=2, max_value=max_workers, value=min(4, max_workers), step=1)
        write_video = st.checkbox("Render Annotated Videos", value=True)
        run_speedup = st.checkbox("Run Isolated Speedup Test", value=True)

        st.divider()
        uploaded_video = None
        demo_seconds = 20
        demo_seed = 7
        detector_mode = "ref"
        line_a = DEMO_LINE_A
        line_b = DEMO_LINE_B
        dist_m = (DEMO_LINE_B - DEMO_LINE_A) / PX_PER_M

        if source_mode == "Synthetic Demo":
            demo_seconds = st.slider("Demo Duration (seconds)", min_value=10, max_value=45, value=20, step=5)
            demo_seed = int(st.number_input("Random Seed", min_value=1, max_value=9999, value=7, step=1))
            detector_mode = "ref"
        else:
            uploaded_video = st.file_uploader("Upload Road Video (Left to Right)", type=["mp4", "avi", "mov"])
            detector_mode = st.selectbox("Detector Backend", ["mog2", "yolo"])
            line_a = int(st.number_input("Line A X-Coordinate (px)", min_value=10, max_value=3800, value=300, step=10))
            line_b = int(st.number_input("Line B X-Coordinate (px)", min_value=20, max_value=3840, value=900, step=10))
            dist_m = float(st.number_input("Real Distance Between Lines (m)", min_value=1.0, max_value=500.0, value=30.0, step=1.0))

        st.caption(f"Detected Host Logical Cores: {cpu_cores}")
        execute_btn = st.button("Run Benchmark", type="primary")

    # معاينة خطوط المعايرة قبل التشغيل في حال رفع فيديو خارجي
    if source_mode == "Upload Video" and uploaded_video is not None and not execute_btn:
        preview_dir = tempfile.mkdtemp(prefix="speedcam_preview_")
        preview_path = os.path.join(preview_dir, "input.mp4")
        try:
            with open(preview_path, "wb") as fh:
                fh.write(uploaded_video.getbuffer())
            preview_img, frame_w = preview_calibration_frame(preview_path, line_a, line_b)
            if preview_img is not None:
                st.subheader("Calibration Preview (Frame 0)")
                if line_a >= line_b or line_b >= frame_w:
                    st.error(f"Invalid calibration: ensure 0 < Line A < Line B < {frame_w}.")
                st.image(preview_img, caption="Adjust Line A and Line B from the sidebar before running.")
        finally:
            shutil.rmtree(preview_dir, ignore_errors=True)

    if execute_btn:
        if source_mode == "Upload Video":
            if uploaded_video is None:
                st.error("Upload a video file before running the benchmark.")
                return
            if line_a >= line_b:
                st.error("Line A X-Coordinate must be strictly less than Line B X-Coordinate.")
                return

        cleanup_previous_run()
        out_dir = tempfile.mkdtemp(prefix="speedcam_run_")
        st.session_state["run_out_dir"] = out_dir

        try:
            truth = None
            if source_mode == "Synthetic Demo":
                video_path = os.path.join(out_dir, "traffic.mp4")
                with st.spinner("Generating synthetic traffic scenario..."):
                    truth = make_video(video_path, seconds=demo_seconds, seed=demo_seed)
            else:
                video_path = os.path.join(out_dir, "uploaded_input.mp4")
                with open(video_path, "wb") as fh:
                    fh.write(uploaded_video.getbuffer())

            cfg = RunConfig(
                video=video_path,
                line_a=line_a,
                line_b=line_b,
                dist_m=dist_m,
                limit=float(speed_limit),
                detector=detector_mode,
                workers=workers,
                out_dir=out_dir,
                write_video=write_video,
                start_method="spawn",
            )

            with st.spinner("Running sequential camera loop..."):
                seq_res = run_camera("sequential", cfg, truth)

            with st.spinner(f"Running parallel camera loop ({workers} workers)..."):
                par_res = run_camera("parallel", cfg, truth)

            speedup_val = None
            if run_speedup:
                with st.spinner("Measuring isolated evidence processing speedup..."):
                    speedup_val = speedup_test(cfg, n_jobs=16)

            st.session_state["benchmark_payload"] = {
                "seq": seq_res,
                "par": par_res,
                "has_truth": truth is not None,
                "speedup": speedup_val,
                "workers": workers,
                "detector": detector_mode,
                "limit": speed_limit,
            }
        except Exception as exc:
            st.error(f"Execution failed: {exc}")
            return

    payload = st.session_state.get("benchmark_payload")
    if not payload:
        st.info("Configure parameters in the sidebar and click 'Run Benchmark' to compare Sequential vs. Parallel execution.")
        return

    seq = payload["seq"]
    par = payload["par"]
    has_truth = payload["has_truth"]
    speedup_val = payload["speedup"]

    seq_rate = compute_catch_rate(seq, has_truth)
    par_rate = compute_catch_rate(par, has_truth)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Parallel FPS", f"{par['fps']:.1f}", delta=f"{par['fps'] - seq['fps']:+.1f} vs Sequential")
    k2.metric("Parallel Catch Rate", f"{par_rate:.1f}%", delta=f"{par_rate - seq_rate:+.1f}%")
    k3.metric("Missed Violations (Seq / Par)", f"{seq['missed']} / {par['missed']}")
    if speedup_val is not None:
        k4.metric(f"Evidence Speedup ({payload['workers']} Workers)", f"{speedup_val:.2f}x")
    elif has_truth:
        k4.metric("Speed MAE (Parallel)", f"{par['mae']:.2f} km/h")

    tab_metrics, tab_videos, tab_evidence = st.tabs(["Performance Metrics", "Annotated Videos", "Captured Evidence"])

    with tab_metrics:
        rows = [
            {"Metric": "Frames Processed", "Sequential": seq["frames"], "Parallel": par["frames"]},
            {"Metric": "Camera Loop Speed (FPS)", "Sequential": round(seq["fps"], 2), "Parallel": round(par["fps"], 2)},
            {"Metric": "Time per Frame (ms)", "Sequential": round(1000.0 / max(seq["fps"], 1e-6), 2), "Parallel": round(1000.0 / max(par["fps"], 1e-6), 2)},
            {"Metric": "Cars Measured", "Sequential": seq["measured"], "Parallel": par["measured"]},
            {"Metric": "Violations Detected", "Sequential": seq["violations"], "Parallel": par["violations"]},
            {"Metric": "Violations Caught", "Sequential": seq["caught"], "Parallel": par["caught"]},
            {"Metric": "Violations Missed", "Sequential": seq["missed"], "Parallel": par["missed"]},
            {"Metric": "Catch Rate (%)", "Sequential": round(seq_rate, 1), "Parallel": round(par_rate, 1)},
        ]
        if has_truth:
            rows.append({"Metric": "Ground Truth Cars", "Sequential": seq["true_cars"], "Parallel": par["true_cars"]})
            rows.append({"Metric": "Speed Error MAE (km/h)", "Sequential": round(seq["mae"], 2), "Parallel": round(par["mae"], 2)})
        if speedup_val is not None:
            rows.append({"Metric": "Isolated Evidence Speedup", "Sequential": "1.00x", "Parallel": f"{speedup_val:.2f}x"})

        st.dataframe(rows, hide_index=True)

        fig = build_comparison_figure(seq, par, has_truth, speedup_val)
        st.pyplot(fig)
        plt.close(fig)

    with tab_videos:
        if not seq.get("video_path") and not par.get("video_path"):
            st.info("Video rendering was disabled for this run.")
        else:
            vcol1, vcol2 = st.columns(2)
            with vcol1:
                st.subheader("Sequential Output (Red = Caught, Orange = Missed)")
                if seq.get("video_path") and os.path.exists(seq["video_path"]):
                    st.video(seq["video_path"])
                    with open(seq["video_path"], "rb") as fh:
                        st.download_button("Download Sequential MP4", fh.read(), file_name="sequential.mp4", mime="video/mp4")
            with vcol2:
                st.subheader("Parallel Output (Red = Caught)")
                if par.get("video_path") and os.path.exists(par["video_path"]):
                    st.video(par["video_path"])
                    with open(par["video_path"], "rb") as fh:
                        st.download_button("Download Parallel MP4", fh.read(), file_name="parallel.mp4", mime="video/mp4")

    with tab_evidence:
        ev_mode = st.radio("Inspect Evidence Folder", ["Parallel", "Sequential"], horizontal=True)
        ev_list = par["evidence_files"] if ev_mode == "Parallel" else seq["evidence_files"]
        if not ev_list:
            st.info(f"No evidence snapshots were captured in {ev_mode} mode.")
        else:
            cols = st.columns(4)
            for idx, item in enumerate(ev_list[:16]):
                with cols[idx % 4]:
                    st.image(item["path"], caption=f"Car #{item['id']} | {item['speed']:.1f} km/h")
            if len(ev_list) > 16:
                st.caption(f"Showing first 16 of {len(ev_list)} captured evidence images.")


if __name__ == "__main__":
    main()
