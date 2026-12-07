import math
import multiprocessing as mp
import os
import random
import shutil
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# ثوابت المشهد الاصطناعي القياسي
W, H, FPS, LANES = 1280, 720, 30, 4
TOP, BOT = 140, 620
LANE_H = (BOT - TOP) / LANES
CAR_W, CAR_H = 70, 34
PX_PER_M = 20.0
DEMO_LINE_A, DEMO_LINE_B = 300, 900
MAX_EVIDENCE_CROP_DIM = 160


@dataclass
class RunConfig:
    video: str
    line_a: int
    line_b: int
    dist_m: float
    limit: float
    detector: str
    workers: int
    out_dir: str
    write_video: bool = True
    start_method: str = "spawn"


def make_video(path: str, seconds: int, seed: int = 7) -> list[dict[str, Any]]:
    # توليد فيديو اصطناعي بموجات متزامنة من المركبات وإرجاع القيم المرجعية الحقيقية
    rng = random.Random(seed)
    bg = np.full((H, W, 3), (60, 110, 70), np.uint8)
    cv2.rectangle(bg, (0, TOP), (W, BOT), (55, 55, 55), -1)
    for x in (DEMO_LINE_A, DEMO_LINE_B):
        cv2.line(bg, (x, TOP), (x, BOT), (230, 230, 230), 2)

    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    cars: list[dict[str, Any]] = []
    truth: list[dict[str, Any]] = []
    last: list[dict[str, Any] | None] = [None] * LANES

    try:
        for f in range(seconds * FPS):
            if f % (2 * FPS) == 10 and f < (seconds - 5) * FPS:
                for lane in range(LANES):
                    v = rng.uniform(50.0, 130.0)
                    step = v / 3.6 * PX_PER_M / FPS
                    prev = last[lane]
                    if prev and prev["x"] < W and (
                        prev["x"] < 2 * CAR_W
                        or (W + CAR_W) / step < (W - prev["x"]) / prev["step"] + 10
                    ):
                        continue
                    if rng.random() < 0.8:
                        car = {
                            "lane": lane,
                            "v": v,
                            "step": step,
                            "x": -CAR_W - rng.randint(0, 6) * step,
                            "color": rng.choice(
                                [(40, 40, 200), (200, 120, 30), (30, 180, 220), (200, 200, 200)]
                            ),
                        }
                        car["fa"] = f + (DEMO_LINE_A - CAR_W / 2 - car["x"]) / step
                        cars.append(car)
                        truth.append(car)
                        last[lane] = car

            frame = bg.copy()
            for car in cars:
                x = int(car["x"])
                y = int(TOP + LANE_H * (car["lane"] + 0.5) - CAR_H / 2)
                cv2.rectangle(frame, (x, y), (x + CAR_W, y + CAR_H), car["color"], -1)
                cv2.rectangle(frame, (x + 40, y + 5), (x + 58, y + CAR_H - 5), (40, 40, 40), -1)
                car["x"] += car["step"]
            out.write(frame)
            cars = [c for c in cars if c["x"] < W]
    finally:
        out.release()

    return truth


class Detector:
    def __init__(self, mode: str, first_frame: np.ndarray, min_area: int = 400):
        self.mode = mode
        self.min_area = min_area
        if mode == "ref":
            self.ref = first_frame.copy()
        elif mode == "mog2":
            self.bs = cv2.createBackgroundSubtractorMOG2(
                history=200, varThreshold=32, detectShadows=True
            )
        elif mode == "yolo":
            try:
                from ultralytics import YOLO
            except ImportError as exc:
                raise RuntimeError(
                    "Detector 'yolo' requires ultralytics, which is not installed in this environment."
                ) from exc
            self.model = YOLO("yolov8n.pt")
        else:
            raise ValueError(f"Unsupported detector mode: {mode}")

    def __call__(self, frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        if self.mode == "yolo":
            res = self.model(frame, classes=[2, 3, 5, 7], verbose=False)[0]
            if res.boxes is None:
                return []
            return [
                (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
                for x1, y1, x2, y2 in res.boxes.xyxy.cpu().numpy()
            ]
        if self.mode == "ref":
            gray = cv2.cvtColor(cv2.absdiff(frame, self.ref), cv2.COLOR_BGR2GRAY)
            mask = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)[1]
        else:
            mask = cv2.threshold(self.bs.apply(frame), 200, 255, cv2.THRESH_BINARY)[1]
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        cnts = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        return [b for b in map(cv2.boundingRect, cnts) if b[2] * b[3] > self.min_area]


class Tracker:
    def __init__(
        self,
        line_a: int,
        line_b: int,
        dist_m: float,
        fps: float,
        max_jump: float = 90.0,
        y_tol: float = 45.0,
    ):
        self.a = line_a
        self.b = line_b
        self.dist = dist_m
        self.fps = fps
        self.max_jump = max_jump
        self.y_tol = y_tol
        self.tracks: list[dict[str, Any]] = []
        self.next_id = 0

    def update(self, boxes: list[tuple[int, int, int, int]], f: int) -> list[dict[str, Any]]:
        free = list(boxes)
        for t in self.tracks:
            cands = [
                b
                for b in free
                if 0 <= b[0] + b[2] / 2 - t["cx"] < self.max_jump
                and abs(b[1] + b[3] / 2 - t["cy"]) < self.y_tol
            ]
            if not cands:
                t["lost"] += 1
                continue
            b = min(
                cands,
                key=lambda box: math.hypot(box[0] + box[2] / 2 - t["cx"], box[1] + box[3] / 2 - t["cy"]),
            )
            free.remove(b)
            old_x = t["cx"]
            new_x = b[0] + b[2] / 2

            # حساب لحظة عبور الخطين بالاستيفاء الخطي بين الإطارات لتقليل خطأ القياس
            if new_x > old_x:
                for line, key in ((self.a, "fa"), (self.b, "fb")):
                    if key not in t and old_x < line <= new_x:
                        t[key] = f - 1 + (line - old_x) / (new_x - old_x)

            if "fa" in t and "fb" in t and "v" not in t:
                dt_frames = t["fb"] - t["fa"]
                if dt_frames > 1e-6:
                    t["v"] = self.dist / (dt_frames / self.fps) * 3.6

            t.update(box=b, cx=new_x, cy=b[1] + b[3] / 2, lost=0)

        for b in free:
            self.tracks.append(
                {
                    "id": self.next_id,
                    "box": b,
                    "cx": b[0] + b[2] / 2,
                    "cy": b[1] + b[3] / 2,
                    "lost": 0,
                }
            )
            self.next_id += 1

        self.tracks = [t for t in self.tracks if t["lost"] < 5]
        return self.tracks


def evidence(job: tuple[str, float, np.ndarray]) -> float:
    # معالجة دليل المخالفة عبر التكبير وإزالة الضوضاء داخل العمليات الفرعية
    path, speed, crop = job
    if crop is None or crop.size == 0:
        return 0.0

    t0 = time.perf_counter()
    h, w = crop.shape[:2]
    max_side = max(h, w)
    if max_side > MAX_EVIDENCE_CROP_DIM:
        # تحديد سقف لأبعاد القص لمنع استنزاف الذاكرة في الفيديوهات عالية الدقة
        scale = MAX_EVIDENCE_CROP_DIM / float(max_side)
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    upscaled = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
    img = cv2.fastNlMeansDenoisingColored(upscaled, None, 7, 7, 7, 21)
    cv2.putText(img, f"{speed:.0f} km/h", (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imwrite(path, img)
    return time.perf_counter() - t0


def crop_car(frame: np.ndarray, box: tuple[int, int, int, int], pad: int = 10) -> np.ndarray:
    h_img, w_img = frame.shape[:2]
    x, y, w, h = box
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(w_img, x + w + pad)
    y2 = min(h_img, y + h + pad)
    if x2 <= x1 or y2 <= y1:
        return np.empty((0, 0, 3), dtype=np.uint8)
    return frame[y1:y2, x1:x2].copy()


def transcode_to_browser_mp4(src_path: str, dst_path: str) -> str:
    # إعادة الترميز إلى H.264 لضمان تشغيل الفيديو داخل متصفحات الويب عبر Streamlit
    ffmpeg_bin = None
    try:
        import imageio_ffmpeg

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = shutil.which("ffmpeg")

    if not ffmpeg_bin or not os.path.exists(src_path):
        return src_path

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        src_path,
        "-vcodec",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "ultrafast",
        "-movflags",
        "+faststart",
        dst_path,
    ]
    proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    if proc.returncode == 0 and os.path.exists(dst_path) and os.path.getsize(dst_path) > 0:
        try:
            os.remove(src_path)
        except OSError:
            pass
        return dst_path
    return src_path


def run_camera(mode: str, cfg: RunConfig, truth: list[dict[str, Any]] | None) -> dict[str, Any]:
    evidence_dir = os.path.join(cfg.out_dir, f"evidence_{mode}")
    shutil.rmtree(evidence_dir, ignore_errors=True)
    os.makedirs(evidence_dir, exist_ok=True)

    cap = cv2.VideoCapture(cfg.video)
    ok, first = cap.read()
    if not ok or first is None:
        cap.release()
        raise RuntimeError(f"Cannot read video file: {cfg.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or float(FPS)
    h, w = first.shape[:2]
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    det = Detector(cfg.detector, first)
    tracker = Tracker(cfg.line_a, cfg.line_b, cfg.dist_m, fps_in)

    raw_video_path = os.path.join(cfg.out_dir, f"{mode}_raw.mp4")
    final_video_path = os.path.join(cfg.out_dir, f"{mode}.mp4")
    writer = None
    if cfg.write_video:
        writer = cv2.VideoWriter(raw_video_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    pool = None
    if mode == "parallel":
        ctx = mp.get_context(cfg.start_method)
        pool = ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx)
        # تهيئة العمليات الفرعية مسبقاً قبل بدء حساب الزمن التشغيلي
        list(pool.map(time.sleep, [0.15] * cfg.workers))

    done: list[dict[str, Any]] = []
    futures = []
    evidence_files: list[dict[str, Any]] = []
    busy_until = -1.0
    frame_idx = 0
    t0 = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            tracks = tracker.update(det(frame), frame_idx)
            for t in tracks:
                if "v" in t and "status" not in t:
                    done.append(t)
                    t["status"] = "ok"
                    if t["v"] <= cfg.limit:
                        continue

                    car_id = t["id"]
                    car_speed = t["v"]
                    img_path = os.path.join(evidence_dir, f"car_{car_id:03d}.jpg")
                    crop = crop_car(frame, t["box"])
                    job = (img_path, car_speed, crop)

                    if pool is not None:
                        futures.append(pool.submit(evidence, job))
                        t["status"] = "caught"
                        evidence_files.append({"id": car_id, "speed": car_speed, "path": img_path})
                    elif frame_idx / fps_in < busy_until:
                        t["status"] = "missed"
                    else:
                        busy_until = frame_idx / fps_in + evidence(job)
                        t["status"] = "caught"
                        evidence_files.append({"id": car_id, "speed": car_speed, "path": img_path})

            if writer is not None:
                cv2.line(frame, (cfg.line_a, 0), (cfg.line_a, h), (230, 230, 230), 2)
                cv2.line(frame, (cfg.line_b, 0), (cfg.line_b, h), (230, 230, 230), 2)
                for t in tracks:
                    x, y, bw, bh = t["box"]
                    status = t.get("status")
                    col = {"caught": (0, 0, 255), "missed": (0, 165, 255)}.get(status, (0, 200, 0))
                    cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
                    if "v" in t:
                        label = f"{t['v']:.0f}" + (" MISSED" if status == "missed" else "")
                        cv2.putText(
                            frame,
                            label,
                            (x, max(15, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            col,
                            2,
                        )
                writer.write(frame)

            frame_idx += 1

        elapsed = max(time.perf_counter() - t0, 1e-6)
        loop_fps = frame_idx / elapsed

        if pool is not None:
            for fu in futures:
                fu.result()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
        cap.release()
        if writer is not None:
            writer.release()

    video_out = None
    if cfg.write_video and os.path.exists(raw_video_path):
        video_out = transcode_to_browser_mp4(raw_video_path, final_video_path)

    result: dict[str, Any] = {
        "mode": mode,
        "frames": frame_idx,
        "fps": loop_fps,
        "measured": len(done),
        "violations": sum(t["v"] > cfg.limit for t in done),
        "caught": sum(t["status"] == "caught" for t in done),
        "missed": sum(t["status"] == "missed" for t in done),
        "video_path": video_out,
        "evidence_files": [e for e in evidence_files if os.path.exists(e["path"])],
    }

    if truth:
        errs = []
        true_caught = 0
        for t in done:
            lane = max(0, min(LANES - 1, int((t["cy"] - TOP) // LANE_H)))
            lane_cars = [c for c in truth if c["lane"] == lane]
            if not lane_cars:
                lane_cars = truth
            matched = min(lane_cars, key=lambda c: abs(c["fa"] - t["fa"]))
            errs.append(abs(t["v"] - matched["v"]))
            if t["status"] == "caught" and matched["v"] > cfg.limit:
                true_caught += 1

        result.update(
            true_cars=len(truth),
            true_violations=sum(c["v"] > cfg.limit for c in truth),
            true_caught=true_caught,
            mae=float(np.mean(errs)) if errs else float("nan"),
        )

    return result


def speedup_test(cfg: RunConfig, n_jobs: int = 16) -> float:
    # اختبار معزول لقياس معامل تسريع معالجة الأدلة مقارنة بالتنفيذ التسلسلي
    cap = cv2.VideoCapture(cfg.video)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return 1.0

    h, w = frame.shape[:2]
    y1 = min(TOP, max(0, h - 60))
    crop = frame[y1 : min(h, y1 + 60), 0 : min(w, 100)].copy()
    batch = [(os.path.join(cfg.out_dir, f"tmp_bench_{i}.jpg"), 100.0, crop) for i in range(n_jobs)]

    try:
        t0 = time.perf_counter()
        for job in batch:
            evidence(job)
        t_seq = max(time.perf_counter() - t0, 1e-6)

        ctx = mp.get_context(cfg.start_method)
        with ProcessPoolExecutor(max_workers=cfg.workers, mp_context=ctx) as ex:
            list(ex.map(evidence, batch[: cfg.workers]))
            t0 = time.perf_counter()
            list(ex.map(evidence, batch))
            t_par = max(time.perf_counter() - t0, 1e-6)
        return t_seq / t_par
    finally:
        for job in batch:
            if os.path.exists(job[0]):
                try:
                    os.remove(job[0])
                except OSError:
                    pass
