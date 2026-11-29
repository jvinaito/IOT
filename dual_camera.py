import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Condition, Event, Thread
from time import monotonic

import cv2
import numpy as np

from camera_preview import publish_previews
from live import (TRACK_PLATE_FORMATS, calibrate, draw_text, normalize_plate,
                  open_camera, read_front_plate, row_spots)
from parking_store import initialize, record_gate_passage, save_spots


ROOT = Path(__file__).resolve().parent
LAYOUT = ROOT / "live_spots.json"
GATE_WINDOW = "Camera cong"
BAY_WINDOW = "Camera bai"
BAY_INTERVAL = 2.0
BAY_BURST_FRAMES = 5
BAY_BURST_INTERVAL = .12
PREVIEW_INTERVAL = .1
GATE_INTERVAL = 5.0
PATTERN = TRACK_PLATE_FORMATS["toy"]


class CameraFeed:
    def __init__(self, camera, frame):
        self.camera = camera
        self.condition = Condition()
        self.stop = Event()
        self.sample = (0, frame, monotonic())
        self.last_read = -1
        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    def capture(self):
        while not self.stop.is_set():
            ok, frame = self.camera.read()
            if not ok or frame is None:
                self.stop.wait(.03)
                continue
            with self.condition:
                self.sample = (self.sample[0] + 1, frame, monotonic())
                self.condition.notify_all()

    def latest(self):
        with self.condition:
            sequence, frame, captured = self.sample
        if monotonic() - captured > 3:
            raise RuntimeError("Mất tín hiệu camera")
        return sequence, frame

    def read(self):
        # Calibration uses the same read interface as OpenCV.
        with self.condition:
            fresh = self.condition.wait_for(lambda: self.sample[0] != self.last_read, timeout=3)
            if not fresh:
                return False, None
            self.last_read, frame, _ = self.sample
            return True, frame

    def close(self):
        self.stop.set()
        self.thread.join()


def frame_sharpness(frame):
    height, width = frame.shape[:2]
    scale = min(1.0, 320 / max(height, width))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def best_ocr_read(ocr, crops, known, min_score, known_min_score=None):
    best = ("", 0.0)
    if not crops:
        return best
    for result in ocr.predict(input=crops, batch_size=len(crops)):
        text = normalize_plate(result.get("rec_text", ""), PATTERN, known)
        score = result.get("rec_score", 0)
        threshold = known_min_score if known_min_score is not None and text in known else min_score
        if text and score >= threshold and score > best[1]:
            best = (text, score)
    return best


def detect_cars(frame, model):
    car_id = next(index for index, name in model.names.items() if name == "Car")
    boxes = model.predict(frame, imgsz=640, classes=[car_id], conf=.45, verbose=False)[0].boxes
    return [tuple(map(int, box.xyxy[0].tolist())) for box in boxes]


def scan_gate(frames, model, ocr, known):
    cars = detect_cars(frames[-1], model)
    if not cars:
        return False, "", 0.0
    car = max(cars, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
    crops = [crop_bay_car(frame, car) for frame in frames]
    crops = [crop for crop in crops if crop[0].size]
    plate, score = read_car_burst(crops, ocr, known) if len(crops) >= 2 else ("", 0.0)
    if not plate:
        plate, score = read_gate_plate_boxes(frames, model, ocr, known)
    return True, plate, score


def read_gate_plate_boxes(frames, model, ocr, known):
    plate_id = next(index for index, name in model.names.items() if name == "License_plate")
    votes = {}
    for frame in sorted(frames, key=frame_sharpness, reverse=True):
        best = ("", 0.0)
        for rotation in (None, cv2.ROTATE_90_COUNTERCLOCKWISE, cv2.ROTATE_90_CLOCKWISE):
            oriented = frame if rotation is None else cv2.rotate(frame, rotation)
            boxes = model.predict(oriented, imgsz=960, classes=[plate_id],
                                  conf=.12, verbose=False)[0].boxes
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                crop = oriented[y1:y2, x1:x2]
                height, width = crop.shape[:2]
                if not height or width < height:
                    continue
                variants = [crop, crop[round(.25 * height):],
                            crop[round(.46 * height):round(.88 * height),
                                 round(.08 * width):round(.90 * width)]]
                reading = best_ocr_read(ocr, [variant for variant in variants if variant.size],
                                        known, .67)
                if reading[1] > best[1]:
                    best = reading
            if best[1] >= .93:
                break
        plate, score = best
        if plate in votes:
            return plate, max(score, votes[plate])
        if plate:
            votes[plate] = score
    return "", 0.0


def locate_bay_cars(frame, model, spots):
    if not spots:
        return {}
    x, y, width, height = cv2.boundingRect(np.concatenate(list(spots.values())))
    pad_x, pad_y = round(.12 * width), round(.12 * height)
    left, top = max(0, x - pad_x), max(0, y - pad_y)
    right = min(frame.shape[1], x + width + pad_x)
    bottom = min(frame.shape[0], y + height + pad_y)
    crop = frame[top:bottom, left:right]
    if crop.size == 0:
        return {}
    cars = {}
    for x1, y1, x2, y2 in detect_cars(crop, model):
        x1, y1, x2, y2 = x1 + left, y1 + top, x2 + left, y2 + top
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        distance, name = max((cv2.pointPolygonTest(polygon, center, True), name)
                             for name, polygon in spots.items())
        if distance >= 0:
            bounds = (x1, y1, x2, y2)
            area = (x2 - x1) * (y2 - y1)
            if name not in cars or area > cars[name][0]:
                cars[name] = (area, bounds)
    return {name: bounds for name, (_, bounds) in cars.items()}


def read_bay_front_strip(frame, car, ocr, known):
    x1, y1, x2, y2 = car
    width, height = x2 - x1, y2 - y1
    crops = []
    for left, right, top, bottom, target_height in (
            (.23, .81, .87, .97, 54), (.18, .84, .86, .98, 54),
            (.125, .81, .795, 1.00, 135), (.06, .68, .77, .98, 102),
            (.05, .67, .766, .981, 102),
            (.14, .86, .90, 1.02, 54),
            (.12, .76, .91, 1.12, 110)):
        crop = frame[y1 + round(top * height):min(frame.shape[0], y1 + round(bottom * height)),
                     x1 + round(left * width):x1 + round(right * width)]
        if crop.size == 0:
            continue
        scale = max(1.0, target_height / crop.shape[0])
        crops.append(cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC))
    # Weak known reads still need the same match in a second camera frame.
    return best_ocr_read(ocr, crops, known, .85, .60)


def read_bay_burst(frames, ocr_engine, known):
    if not ocr_engine:
        from paddleocr import TextRecognition

        ocr_engine.append(TextRecognition(model_name="PP-OCRv5_mobile_rec",
                                          model_dir=str(ROOT / "PP-OCRv5_mobile_rec"),
                                          cpu_threads=2))
    plate, _ = read_car_burst(frames, ocr_engine[0], known)
    return plate


def read_car_burst(frames, ocr, known):
    oriented = []
    for frame, bounds in frames:
        _, _, width, height = bounds
        if width > height:
            frame = cv2.rotate(frame[:height, :width], cv2.ROTATE_90_COUNTERCLOCKWISE)
            bounds = (0, 0, height, width)
        oriented.append((frame, bounds))
    ranked = sorted(oriented, key=lambda sample: frame_sharpness(sample[0][int(.7 * sample[1][3]):]),
                    reverse=True)
    readings = {}
    votes = {}
    for index, (frame, bounds) in enumerate(ranked):
        plate, score = read_bay_front_strip(frame, bounds, ocr, known)
        if plate:
            readings[index] = plate
            if plate in votes:
                return plate, max(score, votes[plate])
            votes[plate] = score
    for index, (frame, bounds) in enumerate(ranked[:3]):
        if index in readings:
            continue
        turned = cv2.rotate(frame, cv2.ROTATE_180)
        height, width = turned.shape[:2]
        for variant, car in ((frame, bounds), (turned, (0, 0, width, height))):
            plate, score = read_front_plate(variant, car, ocr, PATTERN, known)
            if plate:
                readings[index] = plate
                if plate in votes:
                    return plate, max(score, votes[plate])
                votes[plate] = score
                break
    return "", 0.0


def crop_bay_car(frame, car):
    x1, y1, x2, y2 = car
    height, width = frame.shape[:2]
    left, top = max(0, x1), max(0, y1)
    right, bottom = min(width, x2), min(height, y2)
    if right <= left or bottom <= top:
        return frame[:0, :0], (0, 0, 0, 0)
    padding = round(.13 * (bottom - top)) if bottom - top >= right - left else 0
    return (frame[top:min(height, bottom + padding), left:right].copy(),
            (0, 0, right - left, bottom - top))


def clear_departed_plates(occupied, plates, retry_at, misses):
    for name in list(plates):
        if name in occupied:
            misses.pop(name, None)
        else:
            misses[name] = misses.get(name, 0) + 1
            if misses[name] >= 2:
                plates.pop(name)
                misses.pop(name)
    for name in list(retry_at):
        if name not in occupied and name not in plates:
            retry_at.pop(name)


def load_models():
    import torch
    from paddleocr import TextRecognition
    from ultralytics import YOLO

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    gate = YOLO(str(ROOT / "best.pt"))
    bay = YOLO(str(ROOT / "best.pt"))
    ocr = TextRecognition(model_name="PP-OCRv5_mobile_rec",
                          model_dir=str(ROOT / "PP-OCRv5_mobile_rec"), cpu_threads=2)
    return gate, bay, ocr


def run_live(args, gate_model, bay_model, ocr, known):
    with ExitStack() as cameras:
        gate_camera, gate_frame = open_camera(args.gate_camera)
        if gate_camera is None:
            raise RuntimeError(f"Không mở được camera cổng {args.gate_camera}")
        cameras.callback(gate_camera.release)
        bay_camera, bay_frame = open_camera(args.bay_camera)
        if bay_camera is None:
            raise RuntimeError(f"Không mở được camera bãi {args.bay_camera}")
        cameras.callback(bay_camera.release)
        cameras.callback(cv2.destroyAllWindows)
        initialize()
        layout = json.loads(LAYOUT.read_text(encoding="utf-8")) if LAYOUT.exists() else {}
        saved = layout.get("dual_bay", {})
        size = list(bay_frame.shape[:2][::-1])
        names = ("A3", "A2", "A1")
        same_view = saved.get("camera") == args.bay_camera and saved.get("size") == size
        if not same_view:
            saved = {}
        editing = args.calibrate or not saved.get("row")
        gate_job = bay_job = preview_job = bay_read_job = None
        burst = None
        next_capture = next_bay = next_preview = 0.0
        next_gate = 0.0
        gate_seen_plates = {}
        gate_empty_scans = 0
        gate_label = "Space: quet bien" if args.manual_gate else "Cho luot quet..."
        occupied = None
        bay_ocr = []
        bay_plates = {}
        bay_retry = {}
        bay_misses = {}
        bay_cars = {}
        spots = {}
        last_saved_spots = None
        bay_visits = {name: 0 for name in names}
        bay_capture = None
        gate_feed = CameraFeed(gate_camera, gate_frame)
        cameras.callback(gate_feed.close)
        bay_feed = CameraFeed(bay_camera, bay_frame)
        cameras.callback(bay_feed.close)
        last_gate_capture = last_bay_capture = -1
        with ThreadPoolExecutor(max_workers=4) as workers:
            while True:
                gate_sequence, gate_frame = gate_feed.latest()
                bay_sequence, bay_frame = bay_feed.latest()
                if editing:
                    geometry = calibrate(bay_feed, bay_frame, names, saved,
                                         window=BAY_WINDOW, equal_row=True)
                    if geometry is None:
                        return
                    saved = {"camera": args.bay_camera, "size": size, **geometry}
                    layout["dual_bay"] = saved
                    LAYOUT.write_text(json.dumps(layout, indent=2), encoding="utf-8")
                    editing = False
                    occupied = None
                    bay_plates.clear()
                    bay_retry.clear()
                    bay_misses.clear()
                    bay_cars.clear()
                    bay_capture = None
                    next_bay = 0.0
                    spots = {}
                    gate_sequence, gate_frame = gate_feed.latest()
                    bay_sequence, bay_frame = bay_feed.latest()
                if not spots:
                    spots = {name: np.array(polygon, np.int32)
                             for name, polygon in row_spots(saved["row"], names).items()}
                now = monotonic()
                if gate_job is not None and gate_job.done():
                    has_car, plate, score = gate_job.result()
                    gate_job = None
                    gate_empty_scans = 0 if has_car else gate_empty_scans + 1
                    if gate_empty_scans >= 2 or (args.manual_gate and not has_car):
                        gate_seen_plates.clear()
                    if plate:
                        if plate not in gate_seen_plates:
                            gate_seen_plates[plate] = record_gate_passage(plate, score)
                        direction = gate_seen_plates[plate]
                        gate_label = f"{'VAO' if direction == 'in' else 'RA'} {plate}"
                    else:
                        gate_label = "Co xe | Chua doc bien" if has_car else "Chua thay xe"
                if not args.manual_gate and now >= next_gate and burst is None and gate_job is None:
                    burst = []
                    next_capture = now
                    next_gate = now + GATE_INTERVAL
                if burst is not None and now >= next_capture and gate_sequence != last_gate_capture:
                    burst.append(gate_frame.copy())
                    last_gate_capture = gate_sequence
                    next_capture = now + BAY_BURST_INTERVAL
                    if len(burst) == args.frames:
                        gate_job = workers.submit(scan_gate, burst, gate_model, ocr, known)
                        burst = None
                if bay_job and bay_job[0].done():
                    job, scanned_layout = bay_job
                    if scanned_layout is saved:
                        bay_cars = job.result()
                        current = set(bay_cars)
                        for name in current - (occupied or set()):
                            bay_visits[name] += 1
                        occupied = current
                        clear_departed_plates(occupied, bay_plates, bay_retry, bay_misses)
                    bay_job = None
                if bay_job is None and now >= next_bay:
                    bay_job = (workers.submit(locate_bay_cars, bay_frame.copy(), bay_model, spots), saved)
                    next_bay = now + BAY_INTERVAL
                if bay_read_job and bay_read_job[0].done():
                    job, name, visit, scanned_layout = bay_read_job
                    plate = job.result()
                    if scanned_layout is saved and name in bay_cars and visit == bay_visits[name]:
                        if plate:
                            bay_plates[name] = plate
                        else:
                            bay_retry[name] = now + 3
                    bay_read_job = None
                if occupied is not None:
                    current_spots = {name: {"plate": bay_plates.get(name)} for name in occupied}
                    if current_spots != last_saved_spots:
                        save_spots(names, current_spots)
                        last_saved_spots = current_spots
                if bay_capture is None and bay_read_job is None:
                    name = next((name for name in names if name in bay_cars and name not in bay_plates
                                 and now >= bay_retry.get(name, 0)), None)
                    if name is not None:
                        bay_capture = (name, bay_visits[name], [])
                        next_bay_frame = now
                if (bay_capture is not None and now >= next_bay_frame
                        and bay_sequence != last_bay_capture):
                    name, visit, frames = bay_capture
                    if name not in bay_cars or visit != bay_visits[name]:
                        bay_capture = None
                    else:
                        crop = crop_bay_car(bay_frame, bay_cars[name])
                        if not crop[0].size:
                            bay_retry[name] = now + 3
                            bay_capture = None
                        else:
                            frames.append(crop)
                            last_bay_capture = bay_sequence
                            next_bay_frame = now + BAY_BURST_INTERVAL
                            if len(frames) == BAY_BURST_FRAMES:
                                job = workers.submit(read_bay_burst, frames, bay_ocr, known)
                                bay_read_job = (job, name, visit, saved)
                                bay_capture = None
                gate_view = gate_frame.copy()
                bay_view = bay_frame.copy()
                draw_text(gate_view, gate_label, (12, 28))
                gate_mode = "Space: quet tay" if args.manual_gate else "Moi 5 giay | Space: quet ngay"
                draw_text(gate_view, f"Toan khung | {gate_mode}", (12, 54))
                cv2.imshow(GATE_WINDOW, gate_view)
                for name, polygon in spots.items():
                    filled = occupied is not None and name in occupied
                    status = "Dang kiem tra" if occupied is None else (
                        bay_plates.get(name, "Co xe") if filled else "Trong")
                    color = (0, 220, 255) if occupied is None else ((0, 0, 255) if filled else (0, 255, 0))
                    cv2.polylines(bay_view, [polygon], True, color, 2)
                    x, y = polygon[0]
                    draw_text(bay_view, f"{name}: {status}", (int(x), max(55, int(y) - 7)), color)
                draw_text(bay_view, "C: can lai vien | Q: thoat", (12, 28))
                cv2.imshow(BAY_WINDOW, bay_view)
                if preview_job is not None and preview_job.done():
                    try:
                        preview_job.result()
                    except OSError as error:
                        print(f"Lỗi ảnh xem trước trên web: {error}", flush=True)
                    preview_job = None
                if preview_job is None and now >= next_preview:
                    preview_job = workers.submit(publish_previews,
                                                 {"gate": gate_view, "bay": bay_view})
                    next_preview = now + PREVIEW_INTERVAL
                key = cv2.waitKey(15) & 0xFF
                if key in (27, ord("q")) or any(
                    cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                    for window in (GATE_WINDOW, BAY_WINDOW)
                ):
                    return
                if key == ord(" ") and burst is None and gate_job is None:
                    burst = []
                    next_capture = monotonic()
                    next_gate = next_capture + GATE_INTERVAL
                    gate_label = "Dang quet..."
                if key == ord("c"):
                    editing = True


def main():
    parser = argparse.ArgumentParser(description="Đọc biển ở cổng và đếm ô đỗ bằng hai camera")
    parser.add_argument("--gate-camera", type=int)
    parser.add_argument("--bay-camera", type=int)
    parser.add_argument("--frames", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--known-plates", nargs="+", default=[])
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--manual-gate", action="store_true", help="Chỉ quét cổng khi nhấn Space")
    parser.add_argument("--test-images", action="store_true", help="Thử hai ảnh trong Bai")
    args = parser.parse_args()
    known = tuple(dict.fromkeys(text.upper() for text in args.known_plates))
    if any(not PATTERN.fullmatch(text) for text in known):
        parser.error("--known-plates cần biển dạng B789")
    if not args.test_images and (args.gate_camera is None or args.bay_camera is None
                                 or args.gate_camera == args.bay_camera):
        parser.error("Cần hai chỉ số camera khác nhau")
    gate, bay, ocr = load_models()
    if args.test_images:
        lot = cv2.imread(str(ROOT / "Bai" / "1.jpg"))
        entry = cv2.imread(str(ROOT / "Bai" / "2.jpg"))
        if lot is None or entry is None:
            parser.error("Không đọc được Bai/1.jpg hoặc Bai/2.jpg")
        config = json.loads(LAYOUT.read_text(encoding="utf-8"))["example_bay"]
        height, width = lot.shape[:2]
        spots = {name: np.array([(round(x * width), round(y * height)) for x, y in polygon], np.int32)
                 for name, polygon in config.items()}
        _, plate, score = scan_gate([entry] * args.frames, gate, ocr, known)
        occupied = locate_bay_cars(lot, bay, spots)
        print(json.dumps({"gate": plate or None, "ocr_confidence": round(score, 3),
                          "spots": {name: name in occupied for name in spots}}))
    else:
        run_live(args, gate, bay, ocr, known)


if __name__ == "__main__":
    main()
