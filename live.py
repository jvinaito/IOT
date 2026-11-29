import argparse
import json
import re
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from math import dist
from pathlib import Path
from threading import Event
from time import monotonic
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np
from parking_layout import find_spots
from parking_store import initialize, record_reads, save_spots


ROOT = Path(__file__).resolve().parent
LAYOUT = ROOT / "live_spots.json"
WINDOW = "Bai xe USB"
FONT = cv2.FONT_HERSHEY_SIMPLEX
SPOT_SIZE = "7 x 3,5"
UPLOAD_INTERVAL = 1.0
TRACK_DETECT_INTERVAL = 1 / 16
TRACK_DETECT_SIZE = 512
SAMPLE_INTERVAL = 0.2
SAMPLE_WINDOW = 1.0
PLATE_PATTERN = re.compile(r"(?=.*[A-Z])(?=.*[0-9])[A-Z0-9-]{4,10}")
UNREAD_PLATE = "Chua doc bien"
VOTE_WINDOW = 5
TRACK_PLATE_READS = 5
TRACK_PLATE_WINDOW = 10
TRACK_PLATE_SHARE_PERCENT = 70
PARK_SECONDS = 2.5
TRACK_PLATE_FORMATS = {
    "toy": re.compile(r"[A-Z][0-9]{3}"),
    "vn": re.compile(r"[1-9][0-9][A-Z][A-Z0-9]?[-.]?[0-9]{3,5}(?:\.[0-9]{2})?"),
}


@dataclass
class PlateVotes:
    readings: deque = field(default_factory=lambda: deque(maxlen=TRACK_PLATE_WINDOW))
    plate: str = ""

    def observe(self, text, confidence):
        if self.plate or not text:
            return
        self.readings.append((text, confidence))
        if len(self.readings) < TRACK_PLATE_READS:
            return
        counts = Counter(text for text, _ in self.readings)
        confidence_totals = {}
        for text, confidence in self.readings:
            confidence_totals[text] = confidence_totals.get(text, 0.0) + confidence
        winner = max(counts, key=lambda text: (counts[text], confidence_totals[text]))
        if counts[winner] * 100 >= TRACK_PLATE_SHARE_PERCENT * len(self.readings):
            self.plate = winner


@dataclass
class TrackedCar:
    last_seen: float
    votes: PlateVotes = field(default_factory=PlateVotes)
    spot: str = ""
    anchor: tuple = (0.0, 0.0)
    still_since: float = 0.0

    @property
    def plate(self):
        return self.votes.plate

    def update(self, reading, spot, center, tolerance, now):
        self.last_seen = now
        self.votes.observe(*reading)
        if self.spot != spot or dist(self.anchor, center) > tolerance:
            self.spot, self.anchor, self.still_since = spot, center, now
        return bool(spot and now - self.still_since >= PARK_SECONDS)


def stabilize_plates(result, histories):
    for name, labels in result.items():
        if not labels:
            histories.pop(name, None)
            continue
        history = histories.setdefault(name, deque(maxlen=VOTE_WINDOW))
        observed = tuple(dict.fromkeys(label for label in labels if label != UNREAD_PLATE))
        history.append(observed)
        if not observed and (len(history) < 2 or not history[-2]):
            continue
        counts = Counter(plate for scan in history for plate in scan)
        if counts:
            latest = next(scan for scan in reversed(history) if scan)
            winner = max(counts, key=lambda plate: (counts[plate], plate in latest))
            result[name] = [winner]
    return result


def upload_frame(url, frame):
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
    if not ok:
        raise ValueError("Không nén được ảnh JPEG")
    request = Request(url, data=jpeg.tobytes(), headers={"Content-Type": "image/jpeg"},
                      method="POST")
    with urlopen(request, timeout=2.5) as response:
        return response.status


def score_frame(frame, bounds, previous):
    x, y, width, height = bounds
    crop = frame[y:y + height, x:x + width]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if width > 480:
        gray = cv2.resize(gray, (480, max(1, round(height * 480 / width))),
                          interpolation=cv2.INTER_AREA)
    sharpness = cv2.Laplacian(gray, cv2.CV_32F).var()
    motion = float(cv2.absdiff(gray, previous).mean()) if previous is not None else 0.0
    return float(sharpness) / (1.0 + motion / 12.0), gray


def open_camera(index):
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF):
        for prefer_hd in (True, False):
            camera = cv2.VideoCapture(index, backend)
            if not camera.isOpened():
                camera.release()
                break
            if prefer_hd:
                camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            ok, frame = camera.read()
            if ok and frame is not None:
                return camera, frame
            camera.release()
    return None, None


def draw_text(frame, text, position, color=(255, 255, 255)):
    cv2.putText(frame, text, position, FONT, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, position, FONT, 0.65, color, 2, cv2.LINE_AA)


def row_spots(row, names):
    x, y, unit = row
    return {
        name: [(x + i * unit, y), (x + (i + 1) * unit, y),
               (x + (i + 1) * unit, y + 2 * unit), (x + i * unit, y + 2 * unit)]
        for i, name in enumerate(names)
    }


def fit_equal_row(polygons, frame_shape):
    points = np.concatenate([np.asarray(p, dtype=np.int32) for p in polygons.values()])
    x, y, width, height = cv2.boundingRect(points)
    frame_height, frame_width = frame_shape[:2]
    unit = min((width - 1) // len(polygons), (height - 1) // 2,
               (frame_width - 1) // len(polygons), (frame_height - 1) // 2)
    if unit < 10:
        return None
    left = x + (width - 1 - len(polygons) * unit) // 2
    top = y + (height - 1 - 2 * unit) // 2
    return (min(max(0, left), frame_width - 1 - len(polygons) * unit),
            min(max(0, top), frame_height - 1 - 2 * unit), unit)


def resize_equal_row(row, count, frame_shape, factor):
    x, y, unit = row
    height, width = frame_shape[:2]
    new_unit = min(max(10, round(unit * factor)), (width - 1) // count, (height - 1) // 2)
    left = x + round(count * (unit - new_unit) / 2)
    top = y + unit - new_unit
    return (min(max(0, left), width - 1 - count * new_unit),
            min(max(0, top), height - 1 - 2 * new_unit), new_unit)


def calibrate(camera, frame, spot_names, saved_layout, window=WINDOW, equal_row=False):
    row = saved_layout.get("row")
    frozen = False
    drag = None
    candidate = None
    saved_polygons = {name: np.array(points, dtype=np.int32)
                      for name, points in saved_layout.get("polygons", {}).items()}
    if equal_row:
        if not row and saved_polygons:
            row = fit_equal_row(saved_polygons, frame.shape)
            if row:
                row = resize_equal_row(row, len(spot_names), frame.shape, 1.30)
        saved_polygons = {}
    detected = None
    height, width = frame.shape[:2]
    count = len(spot_names)

    def edit_box(event, x, y, flags, param):
        nonlocal row, drag, candidate, detected
        if not frozen:
            return
        x = min(max(x, 0), width - 1)
        y = min(max(y, 0), height - 1)
        if event == cv2.EVENT_RBUTTONDOWN:
            row = drag = candidate = detected = None
        if event == cv2.EVENT_LBUTTONDOWN:
            detected = None
            drag = ("size", x, y)
            if row:
                left, top, unit = row
                right, bottom = left + count * unit, top + 2 * unit
                for px, py, ox, oy in ((left, top, right, bottom), (right, top, left, bottom),
                                       (left, bottom, right, top), (right, bottom, left, top)):
                    if (x - px) ** 2 + (y - py) ** 2 <= 18 ** 2:
                        drag = ("size", ox, oy)
                        break
                else:
                    if left <= x <= right and top <= y <= bottom:
                        drag = ("move", x - left, y - top)
        if drag is None or event not in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            return
        mode, anchor_x, anchor_y = drag
        if mode == "move":
            unit = row[2]
            left = min(max(x - anchor_x, 0), width - 1 - count * unit)
            top = min(max(y - anchor_y, 0), height - 1 - 2 * unit)
        else:
            dx, dy = x - anchor_x, y - anchor_y
            unit = min(abs(dx) // count, abs(dy) // 2)
            left = anchor_x - count * unit if dx < 0 else anchor_x
            top = anchor_y - 2 * unit if dy < 0 else anchor_y
        candidate = (left, top, unit)
        if event == cv2.EVENT_LBUTTONUP:
            if unit >= 10:
                row = candidate
            drag = candidate = None

    cv2.imshow(window, frame)
    cv2.setMouseCallback(window, edit_box)
    try:
        while True:
            preview = frame.copy()
            visible_row = candidate if candidate and candidate[2] else row
            visible_spots = detected or (row_spots(visible_row, spot_names) if visible_row else saved_polygons)
            if visible_spots:
                for name, corners in visible_spots.items():
                    color = (0, 255, 255)
                    cv2.polylines(preview, [np.array(corners, dtype=np.int32)], True, color, 2)
                    x, y = corners[0]
                    draw_text(preview, name, (x + 10, max(78, y + 25)), color)
                if frozen and detected is None and visible_row:
                    x, y, unit = visible_row
                    for px in (x, x + count * unit):
                        for py in (y, y + 2 * unit):
                            cv2.circle(preview, (px, py), 7, (0, 255, 255), -1)
            prompt = ("Keo ca hang | Keo goc de doi co | Chuot phai: ve lai"
                      if frozen else "Can goc camera | Space: dung hinh de keo khung | Esc: thoat")
            draw_text(preview, prompt, (12, 28))
            if frozen:
                help_text = ("+/-: doi co | A: tu tim vien | Enter: luu"
                             if equal_row else "A: tu tim vien | Enter: luu | Space: xem camera")
                draw_text(preview, help_text, (12, 54))
            cv2.imshow(window, preview)
            key = cv2.waitKey(30) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return None
            if key == ord(" "):
                frozen = not frozen
                drag = candidate = detected = None
            if equal_row and row and key in (ord("+"), ord("="), ord("-")):
                row = resize_equal_row(row, count, frame.shape, 1 / 1.15 if key == ord("-") else 1.15)
                frozen = True
                drag = candidate = detected = None
            if key == ord("a"):
                detected = find_spots(frame, spot_names)
                if equal_row and detected is not None:
                    proposed = fit_equal_row(detected, frame.shape)
                    if proposed is not None:
                        row = proposed
                    detected = None
                    if proposed is not None:
                        frozen = True
                        continue
                frozen = True
                if detected is None:
                    print("Không tìm đủ viền ô. Thử với bãi trống hoặc kéo khung tay.", flush=True)
            if not frozen:
                ok, frame = camera.read()
                if not ok or frame is None:
                    raise RuntimeError("Mất tín hiệu camera.")
            if frozen and key in (10, 13):
                if detected is not None or (not row and saved_polygons):
                    return {"polygons": {name: polygon.tolist()
                                         for name, polygon in (detected or saved_polygons).items()}}
                if row:
                    return {"row": row}
    finally:
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1:
            cv2.setMouseCallback(window, lambda *unused: None)


def normalize_plate(text, pattern, known_plates=()):
    text = "".join(text.upper().split())
    if pattern.fullmatch(text):
        return text
    if pattern is not TRACK_PLATE_FORMATS["toy"] or len(text) != 4:
        return ""
    digits = text[1:].translate(str.maketrans("OQIBS", "00185"))
    matches = [plate for plate in known_plates if plate[1:] == digits
               and (plate[0] == text[0] or (text[0] == "0" and plate[0] in "DOQ"))]
    if len(matches) == 1:
        return matches[0]
    corrected = text[0] + digits
    return corrected if pattern.fullmatch(corrected) else ""


def read_front_plate(frame, car, ocr, pattern=PLATE_PATTERN, known_plates=()):
    x1, y1, x2, y2 = car
    w, h = x2 - x1, y2 - y1
    best = ("", 0.0)
    contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    for left, right, top, bottom in ((.18, .80, .67, .93), (.36, .90, .60, .92),
                                     (.36, .98, .87, .97), (.12, .88, .87, .97),
                                     (.02, .64, .87, .97), (.30, .76, .88, 1.06),
                                     (.11, .51, .71, .87), (.22, .72, .72, .91),
                                     (.12, .96, .80, .98), (.18, .95, .90, 1.04)):
        start_y = max(0, y1 + round(top * h))
        end_y = min(frame.shape[0], y1 + round(bottom * h))
        crop = frame[start_y:end_y, x1 + round(left * w):x1 + round(right * w)]
        if crop.size == 0:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        enhanced = cv2.cvtColor(contrast.apply(gray), cv2.COLOR_GRAY2BGR)
        if enhanced.shape[0] < 48:
            scale = 48 / enhanced.shape[0]
            enhanced = cv2.resize(enhanced, None, fx=scale, fy=scale,
                                  interpolation=cv2.INTER_CUBIC)
        denoised = cv2.medianBlur(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY), 3)
        binary = cv2.adaptiveThreshold(denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY, 15, 8)
        for variant in (crop, enhanced, cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)):
            for result in ocr.predict(input=variant):
                text = normalize_plate(result.get("rec_text", ""), pattern, known_plates)
                score = result.get("rec_score", 0)
                if score > best[1] and text:
                    best = (text, score)
            if best[1] >= .93:
                return best
    if best[1] >= .85:
        return best

    # A small tilt can make a handwritten D look like a zero to OCR.
    for left, right, top, bottom in ((.39, .90, .83, .936), (.34, .92, .82, .95)):
        crop = frame[max(0, y1 + round(top * h)):min(frame.shape[0], y1 + round(bottom * h)),
                     x1 + round(left * w):x1 + round(right * w)]
        if crop.size == 0:
            continue
        height, width = crop.shape[:2]
        for angle in (-12, -7, 7, 12):
            transform = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
            straightened = cv2.warpAffine(crop, transform, (width, height),
                                          borderMode=cv2.BORDER_REPLICATE)
            gray = cv2.cvtColor(straightened, cv2.COLOR_BGR2GRAY)
            normalized = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
            for variant in (straightened, cv2.cvtColor(normalized, cv2.COLOR_GRAY2BGR)):
                for result in ocr.predict(input=variant):
                    text = normalize_plate(result.get("rec_text", ""), pattern, known_plates)
                    score = result.get("rec_score", 0)
                    if score >= .85 and score > best[1] and text:
                        best = (text, score)
        if best[1] >= .85:
            return best
    return "", 0.0


def recognize(frame, model, ocr, spots, class_ids, tracks=None, plate_format=None):
    now = monotonic()
    height, width = frame.shape[:2]
    if height > width:
        frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        spots = {name: np.column_stack((polygon[:, 1], width - 1 - polygon[:, 0]))
                 for name, polygon in spots.items()}
    car_id, plate_id = class_ids
    options = dict(imgsz=1280, conf=0.09, classes=[car_id, plate_id], verbose=False)
    if tracks is None:
        boxes = model(frame, **options)[0].boxes
    else:
        boxes = model.track(frame, persist=True, tracker="bytetrack.yaml", **options)[0].boxes
    cars = []
    plates = []
    ids = {}
    for box in boxes:
        bounds = tuple(map(int, box.xyxy[0].tolist()))
        if int(box.cls.item()) == car_id:
            if box.conf.item() >= 0.25 and (tracks is None or box.id is not None):
                cars.append(bounds)
                if tracks is not None:
                    ids[bounds] = int(box.id.item())
        else:
            plates.append(bounds)

    # YOLO sometimes labels a part of the toy as a second car.
    cars = [car for car in cars if not any(
        other != car and other[0] <= car[0] and other[1] <= car[1]
        and other[2] >= car[2] and other[3] >= car[3] for other in cars
    )]
    if tracks is not None:
        present = {ids[car] for car in cars}
        for track_id, state in list(tracks.items()):
            if track_id not in present:
                state.spot = ""
                if now - state.last_seen > 5:
                    del tracks[track_id]
    car_plates = {}
    pattern = plate_format or PLATE_PATTERN
    for x1, y1, x2, y2 in plates:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        candidates = [car for car in cars if car[0] <= cx <= car[2] and car[1] <= cy <= car[3]
                      and (tracks is None or ids[car] not in tracks or not tracks[ids[car]].plate)]
        if x2 <= x1 or y2 <= y1 or not candidates:
            continue
        car = min(candidates, key=lambda bounds: (bounds[2] - bounds[0]) * (bounds[3] - bounds[1]))
        for result in ocr.predict(input=frame[y1:y2, x1:x2]):
            plate = "".join(result.get("rec_text", "").upper().split())
            score = result.get("rec_score", 0)
            if score >= 0.60 and pattern.fullmatch(plate):
                if car not in car_plates or score > car_plates[car][1]:
                    car_plates[car] = (plate, score)

    parked = {name: [] for name in spots}
    confirmed = {}
    for car in cars:
        x1, y1, x2, y2 = car
        if x2 <= x1 or y2 <= y1:
            continue
        if tracks is not None:
            track_id = ids[car]
            state = tracks.setdefault(track_id, TrackedCar(now))
            center = ((x1 + x2) / 2, (y1 + y2) / 2)
            distance, name = max(((cv2.pointPolygonTest(polygon, center, True), name)
                                  for name, polygon in spots.items()), default=(-1, ""))
            if distance < 0:
                name = ""
            if not state.plate and car not in car_plates:
                plate = read_front_plate(frame, car, ocr, pattern)
                if plate[0]:
                    car_plates[car] = plate
            previous_plate = state.plate
            moving = not state.update(car_plates.get(car, ("", 0)), name, center,
                                      max(4, min(x2 - x1, y2 - y1) * .07), now)
            if state.plate and not previous_plate:
                print(f"Đã chốt biển {state.plate} cho xe ID {track_id}", flush=True)
            if name:
                plate_label = state.plate or "Dang doc bien"
                status = "Dang vao o" if moving else "Da do"
                parked[name].append(f"{status} | ID {track_id} | {plate_label}")
                if not moving:
                    confirmed.setdefault(name, {"track_id": track_id, "plate": state.plate or None})
            continue
        footprint = np.array([(x1, y1), (x2, y1), (x2, y2), (x1, y2)], dtype=np.int32)
        overlaps = [(cv2.intersectConvexConvex(polygon, footprint)[0], name)
                    for name, polygon in spots.items()]
        overlap, name = max(overlaps, default=(0, ""))
        if overlap < .25 * (x2 - x1) * (y2 - y1):
            continue
        if car not in car_plates:
            plate = read_front_plate(frame, car, ocr)
            if plate[0]:
                car_plates[car] = plate
        parked[name].append(car_plates.get(car, (UNREAD_PLATE, 0))[0])
    return (parked, confirmed) if tracks is not None else parked


def gate_loop(camera, frame, stop, plate_format, preview=None):
    if preview is not None:
        preview.append(frame)
    from ultralytics import YOLO
    from paddleocr import TextRecognition

    model = YOLO(str(ROOT / "best.pt"))
    ocr = TextRecognition(model_name="PP-OCRv5_mobile_rec",
                          model_dir=str(ROOT / "PP-OCRv5_mobile_rec"))
    names = {name: index for index, name in model.names.items()}
    tracks = {}
    written = set()
    while not stop.is_set():
        recognize(frame, model, ocr, {}, (names["Car"], names["License_plate"]),
                  tracks, plate_format)
        written.intersection_update(tracks)
        for track_id, state in tracks.items():
            if state.plate and track_id not in written:
                with (ROOT / "gate_events.jsonl").open("a", encoding="utf-8") as log:
                    event = {"plate": state.plate, "gate_track_id": track_id,
                             "time": datetime.now().astimezone().isoformat(timespec="seconds")}
                    log.write(json.dumps(event) + "\n")
                written.add(track_id)
                record_reads("gate", {track_id: (state.plate, None)})
                print(f"Cổng vào: {state.plate}", flush=True)
        ok, frame = camera.read()
        if not ok or frame is None:
            raise RuntimeError("Mất tín hiệu camera cổng")
        if preview is not None:
            preview.append(frame)


def recognize_samples(frames, model, ocr, spots, class_ids):
    result = recognize(frames[0], model, ocr, spots, class_ids)
    unread = {name: spots[name] for name, labels in result.items()
              if labels and all(label == UNREAD_PLATE for label in labels)}
    if unread and len(frames) > 1:
        retry = recognize(frames[1], model, ocr, unread, class_ids)
        for name, labels in retry.items():
            if any(label != UNREAD_PLATE for label in labels):
                result[name] = labels
    return result


def annotate(frame, spots, parked):
    preview = frame.copy()
    if parked is None:
        draw_text(preview, "Dang quet bai xe...", (12, 28))
        for polygon in spots.values():
            cv2.polylines(preview, [polygon], True, (0, 255, 255), 3)
        return preview
    free = 0
    for name, polygon in spots.items():
        labels = parked[name]
        free += not labels
        color = (0, 0, 255) if labels else (0, 255, 0)
        cv2.polylines(preview, [polygon], True, color, 3)
        x, y = polygon[0]
        plates_read = list(dict.fromkeys(label for label in labels if label != UNREAD_PLATE))
        status = ", ".join(plates_read) if plates_read else (UNREAD_PLATE if labels else "Trong")
        draw_text(preview, f"{name}: {status}", (int(x), max(50, int(y) - 8)), color)

    draw_text(preview, f"Trong: {free}/{len(spots)} | Co xe: {len(spots) - free} | O: {SPOT_SIZE} | C: chon o | Q: thoat",
              (12, 28))
    return preview


def detect_tracks(model, tracker, frame, car_id, min_confidence=0.45, plate_id=None, image_size=960):
    classes = [car_id] if plate_id is None else [car_id, plate_id]
    detected = model.predict(frame, classes=classes, imgsz=image_size,
                             conf=min(0.15, min_confidence), iou=0.45,
                             verbose=False)[0].boxes.cpu().numpy()
    boxes = detected[(detected.cls == car_id) & (detected.conf >= min_confidence)]
    coordinates = boxes.xyxy
    kept = []
    for index, (left, top, right, bottom) in enumerate(coordinates):
        area = (right - left) * (bottom - top)
        if area <= 0:
            continue
        for x1, y1, x2, y2 in coordinates:
            other_area = (x2 - x1) * (y2 - y1)
            overlap = max(0, min(right, x2) - max(left, x1)) * max(0, min(bottom, y2) - max(top, y1))
            if other_area > 1.35 * area and overlap > .92 * area:
                break
        else:
            kept.append(index)
    detections = boxes[kept]
    regions = detected.xyxy[detected.cls == plate_id] if plate_id is not None else ()
    if tracker is None:
        ordered = sorted(detections.xyxy, key=lambda bounds: (bounds[0] + bounds[2]) / 2)
        return [(index, tuple(map(int, bounds))) for index, bounds in enumerate(ordered, 1)], regions
    tracks = tracker.update(detections, frame)
    visible = [(int(track[4]), tuple(map(int, detections.xyxy[int(track[-1])])))
               for track in tracks]
    return visible, regions


def read_track_plates(frame, visible, regions, engine, pattern, known_plates=()):
    if not engine:
        from paddleocr import TextRecognition

        engine.append(TextRecognition(model_name="PP-OCRv5_mobile_rec",
                                      model_dir=str(ROOT / "PP-OCRv5_mobile_rec"),
                                      cpu_threads=2))
    ocr = engine[0]
    results = {}
    for track_id, car in visible:
        x1, y1, x2, y2 = car
        best = ("", 0.0)
        for left, top, right, bottom in regions.astype(int):
            if not (x1 <= (left + right) / 2 <= x2 and y1 <= (top + bottom) / 2 <= y2):
                continue
            crop = frame[top:bottom, left:right]
            if crop.size == 0:
                continue
            for result in ocr.predict(input=crop):
                text = normalize_plate(result.get("rec_text", ""), pattern, known_plates)
                score = result.get("rec_score", 0)
                if score >= .65 and score > best[1] and text:
                    best = (text, score)
        results[track_id] = best if best[0] else read_front_plate(frame, car, ocr, pattern, known_plates)
    return results


def snapshot_only(model, camera, frame, min_confidence, pattern, server_url, known_plates):
    window = "Quet bien so"
    result_window = "Ket qua lan quet"
    names = {name: index for index, name in model.names.items()}
    engine = []
    capture_requested = False

    def click(event, x, y, flags, param):
        nonlocal capture_requested
        if event == cv2.EVENT_LBUTTONDOWN and 12 <= x <= 235 and 10 <= y <= 51:
            capture_requested = True

    def scan(image):
        cars, regions = detect_tracks(model, None, image, names["Car"],
                                      min_confidence, names["License_plate"], image_size=640)
        plates = read_track_plates(image, cars, regions, engine, pattern, known_plates) if cars else {}
        record_reads("capture", plates)
        for car_id, (x1, y1, x2, y2) in cars:
            plate = plates.get(car_id, ("", 0))[0] or UNREAD_PLATE
            color = (0, 255, 0) if plate != UNREAD_PLATE else (0, 220, 255)
            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            draw_text(image, f"ID {car_id} | {plate}", (x1, max(35, y1 - 6)), color)
        if not cars:
            draw_text(image, "Khong thay xe", (12, 28))
        return image

    future = upload = None
    next_upload = 0.0
    cv2.imshow(window, frame)
    cv2.setMouseCallback(window, click)
    with ThreadPoolExecutor(max_workers=2) as workers:
        while True:
            now = monotonic()
            if future is not None and future.done():
                try:
                    cv2.imshow(result_window, future.result())
                except Exception as error:
                    print(f"Lỗi quét biển: {error}", flush=True)
                future = None
            if upload is not None and upload.done():
                try:
                    upload.result()
                except Exception as error:
                    print(f"Lỗi gửi ảnh server: {error}", flush=True)
                upload = None
            if server_url and upload is None and now >= next_upload:
                upload = workers.submit(upload_frame, server_url, frame.copy())
                next_upload = now + UPLOAD_INTERVAL
            preview = frame.copy()
            color = (75, 75, 75) if future is not None else (55, 110, 30)
            cv2.rectangle(preview, (12, 10), (235, 51), color, cv2.FILLED)
            draw_text(preview, "Dang quet..." if future is not None else "Chup va quet [Space]",
                      (21, 37))
            cv2.imshow(window, preview)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
            if capture_requested or key == ord(" "):
                capture_requested = False
                if future is None:
                    future = workers.submit(scan, frame.copy())
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Mất tín hiệu camera.")


def track_only(model, camera, frame, server_url, min_confidence, pattern,
               image_size=TRACK_DETECT_SIZE, known_plates=()):
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    from ultralytics.utils.checks import check_yaml

    window = "Test ByteTrack"
    car_id = next(index for index, name in model.names.items() if name == "Car")
    plate_id = next(index for index, name in model.names.items() if name == "License_plate")
    tracker = BYTETracker(IterableSimpleNamespace(**YAML.load(check_yaml("bytetrack.yaml"))))
    pending = None
    pending_ocr = None
    pending_detection = None
    visible = []
    detected_at = 0.0
    next_upload = 0.0
    next_ocr = 0.0
    next_detection = 0.0
    engine = []
    votes = {}
    last_seen = {}
    with ThreadPoolExecutor(max_workers=3) as workers:
        while True:
            now = monotonic()
            if pending and pending.done():
                try:
                    pending.result()
                except Exception as error:
                    print(f"Lỗi gửi ảnh server: {error}", flush=True)
                pending = None
            if server_url and pending is None and now >= next_upload:
                pending = workers.submit(upload_frame, server_url, frame.copy())
                next_upload = now + UPLOAD_INTERVAL

            if pending_detection is not None and pending_detection[0].done():
                detection, source, captured_at = pending_detection
                pending_detection = None
                try:
                    visible, regions = detection.result()
                    detected_at = captured_at
                    for track_id, _ in visible:
                        last_seen[track_id] = now
                    unread = [(track_id, bounds) for track_id, bounds in visible
                              if track_id not in votes or not votes[track_id].plate]
                    if unread and pending_ocr is None and now >= next_ocr:
                        pending_ocr = workers.submit(read_track_plates, source, unread,
                                                     regions, engine, pattern, known_plates)
                        next_ocr = now + 0.6
                except Exception as error:
                    visible = []
                    print(f"Lỗi phát hiện xe: {error}", flush=True)
            if pending_detection is None and now >= next_detection:
                source = frame.copy()
                detection = workers.submit(detect_tracks, model, tracker, source, car_id,
                                           min_confidence, plate_id, image_size)
                pending_detection = (detection, source, now)
                next_detection = now + TRACK_DETECT_INTERVAL
            for track_id, seen in list(last_seen.items()):
                if now - seen > 5:
                    del last_seen[track_id]
                    votes.pop(track_id, None)
            if pending_ocr and pending_ocr.done():
                try:
                    for track_id, (text, confidence) in pending_ocr.result().items():
                        if track_id in last_seen and text:
                            tally = votes.setdefault(track_id, PlateVotes())
                            previous_plate = tally.plate
                            tally.observe(text, confidence)
                            if tally.plate and not previous_plate:
                                best_score = max(score for value, score in tally.readings
                                                 if value == tally.plate)
                                record_reads("tracking", {track_id: (tally.plate, best_score)})
                except Exception as error:
                    print(f"Lỗi OCR tracking: {error}", flush=True)
                pending_ocr = None
            displayed = visible if now - detected_at <= 0.5 else ()
            for track_id, (x1, y1, x2, y2) in displayed:
                color = (80 + track_id * 37 % 176, 80 + track_id * 67 % 176,
                         80 + track_id * 103 % 176)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                tally = votes.get(track_id)
                plate = (tally.plate if tally and tally.plate
                         else f"Dang doc bien ({len(tally.readings) if tally else 0} luot)")
                draw_text(frame, f"ID {track_id} | {plate}", (x1, max(52, y1 - 6)), color)
            draw_text(frame, f"ByteTrack | Xe dang theo doi: {len(displayed)} | Q: thoat", (12, 28))
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("Mất tín hiệu camera.")


def main():
    parser = argparse.ArgumentParser(description="Đếm chỗ đỗ và đọc biển số qua camera USB")
    parser.add_argument("--camera", type=int, default=0, help="Chỉ số camera USB")
    parser.add_argument("--spots", nargs="+", default=["Trai", "Giua", "A1"],
                        help="Tên ô theo thứ tự đánh dấu")
    parser.add_argument("--probe", action="store_true", help="Thử mở camera 0 đến 3")
    parser.add_argument("--calibrate", action="store_true", help="Căn lại góc và chọn lại ô đỗ")
    parser.add_argument("--server-url", help="URL nhận ảnh JPEG qua HTTP POST mỗi giây")
    parser.add_argument("--tracking", action="store_true", help="Test OCR và tracking với một camera")
    test_mode = parser.add_mutually_exclusive_group()
    test_mode.add_argument("--track-only", action="store_true", help="Hiển thị khung và ID ByteTrack")
    test_mode.add_argument("--scan-only", action="store_true", help="Chụp và quét biển số khi nhấn nút")
    parser.add_argument("--known-plates", nargs="+", default=[], metavar="BIEN",
                        help="Biển mô hình đã biết để gỡ nhầm D/O/Q với 0 khi quét tay")
    parser.add_argument("--car-conf", type=float, default=0.45, help="Ngưỡng tin cậy xe khi test tracking")
    parser.add_argument("--detect-size", type=int, choices=(512, 640, 960, 1280),
                        default=TRACK_DETECT_SIZE, help="Kích thước ảnh YOLO khi test tracking")
    parser.add_argument("--gate-camera", type=int, help="Chỉ số camera riêng đặt ở cổng")
    parser.add_argument("--plate-format", choices=TRACK_PLATE_FORMATS, default="toy",
                        help="Định dạng biển dùng khi tracking")
    args = parser.parse_args()
    known_plates = tuple(dict.fromkeys(plate.upper() for plate in args.known_plates))
    if known_plates and (not (args.scan_only or args.track_only) or args.plate_format != "toy"
                         or not all(TRACK_PLATE_FORMATS["toy"].fullmatch(plate)
                                    for plate in known_plates)):
        parser.error("--known-plates dùng với --scan-only hoặc --track-only và biển mô hình như D102")
    if not 0 < args.car_conf <= 1:
        parser.error("--car-conf phải lớn hơn 0 và không vượt quá 1")
    if (args.track_only or args.scan_only) and (args.tracking or args.gate_camera is not None or args.calibrate):
        parser.error("Chế độ test chỉ dùng một camera")
    if len(set(args.spots)) != len(args.spots):
        parser.error("Tên các ô đỗ phải khác nhau")
    if args.gate_camera == args.camera:
        parser.error("Camera cổng và camera bãi cần hai chỉ số khác nhau")
    if args.gate_camera is not None:
        args.tracking = True
    if args.server_url:
        url = urlsplit(args.server_url)
        if url.scheme not in ("http", "https") or not url.hostname:
            parser.error("--server-url phải là URL HTTP hoặc HTTPS đầy đủ")
    if args.probe:
        for index in range(4):
            camera, frame = open_camera(index)
            if camera is None:
                print(f"Camera {index}: không đọc được")
                continue
            height, width = frame.shape[:2]
            print(f"Camera {index}: đọc được {width}x{height}")
            camera.release()
        return

    camera, frame = open_camera(args.camera)
    if camera is None:
        parser.exit(1, f"Không đọc được camera {args.camera}. Dùng --probe để dò camera.\n")

    initialize()
    if args.track_only or args.scan_only:
        try:
            import torch
            from ultralytics import YOLO

            torch.set_num_threads(2)
            cv2.setNumThreads(1)
            model = YOLO(str(ROOT / "best.pt"))
            pattern = TRACK_PLATE_FORMATS[args.plate_format]
            if args.scan_only:
                snapshot_only(model, camera, frame, args.car_conf, pattern, args.server_url, known_plates)
            else:
                track_only(model, camera, frame, args.server_url, args.car_conf, pattern,
                           args.detect_size, known_plates)
        finally:
            camera.release()
            cv2.destroyAllWindows()
        return

    workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix="parking")
    gate_camera = gate_future = None
    gate_stop = Event()
    gate_preview = deque(maxlen=1)
    try:
        if args.gate_camera is not None:
            gate_camera, gate_frame = open_camera(args.gate_camera)
            if gate_camera is None:
                parser.exit(1, f"Không đọc được camera cổng {args.gate_camera}.\n")
            gate_future = workers.submit(gate_loop, gate_camera, gate_frame, gate_stop,
                                         TRACK_PLATE_FORMATS[args.plate_format], gate_preview)
        model = None
        pending_scan = pending_upload = None
        parked = None
        histories = {}
        tracks = {}
        saved_parking = None
        next_upload = 0.0
        next_sample = 0.0
        samples = deque()
        previous_sample = None
        height, width = frame.shape[:2]
        layout = json.loads(LAYOUT.read_text(encoding="utf-8")) if LAYOUT.exists() else {}
        if (layout.get("camera") != args.camera or layout.get("size") != [width, height]
                or layout.get("names") != args.spots
                or not (layout.get("row") or layout.get("polygons"))):
            layout = {}
        editing = args.calibrate or not layout
        polygons = {}

        while True:
            if gate_future is not None and gate_future.done():
                try:
                    gate_future.result()
                except Exception as error:
                    print(f"Lỗi camera cổng: {error}", flush=True)
                gate_future = None
            if editing:
                geometry = calibrate(camera, frame, args.spots, layout)
                if geometry is None:
                    break
                layout = {"camera": args.camera, "size": [width, height], "names": args.spots,
                          **geometry}
                existing_layout = json.loads(LAYOUT.read_text(encoding="utf-8")) if LAYOUT.exists() else {}
                layout.update({name: existing_layout[name] for name in ("dual_bay", "example_bay", "gate_roi")
                               if name in existing_layout})
                LAYOUT.write_text(json.dumps(layout, indent=2), encoding="utf-8")
                editing = False
                # An in-flight scan uses the previous layout. Discard its result.
                parked = None
                histories.clear()
                tracks = {}
                polygons = {}
                next_upload = 0.0
                next_sample = 0.0
                samples.clear()
                previous_sample = None
            if model is None:
                preview = frame.copy()
                draw_text(preview, "Dang nap YOLO va PaddleOCR...", (12, 28))
                cv2.imshow(WINDOW, preview)
                cv2.waitKey(1)
                from ultralytics import YOLO
                from paddleocr import TextRecognition

                model = YOLO(str(ROOT / "best.pt"))
                ocr = TextRecognition(model_name="PP-OCRv5_mobile_rec",
                                      model_dir=str(ROOT / "PP-OCRv5_mobile_rec"))
                names = {name: index for index, name in model.names.items()}
                class_ids = (names["Car"], names["License_plate"])
            if not polygons:
                geometry = layout.get("polygons") or row_spots(layout["row"], args.spots)
                polygons = {name: np.array(points, dtype=np.int32)
                            for name, points in geometry.items()}
                bounds = cv2.boundingRect(np.concatenate(list(polygons.values())))
            now = monotonic()
            if now >= next_sample:
                score, previous_sample = score_frame(frame, bounds, previous_sample)
                samples.append((now, score, frame.copy()))
                next_sample = now + SAMPLE_INTERVAL
            while samples and now - samples[0][0] > SAMPLE_WINDOW:
                samples.popleft()
            if pending_scan and pending_scan[0].done():
                future, scanned_layout = pending_scan
                pending_scan = None
                try:
                    result = future.result()
                    if scanned_layout is polygons:
                        if args.tracking:
                            parked, confirmed = result
                            if confirmed != saved_parking:
                                save_spots(args.spots, confirmed)
                                parked_reads = {
                                    entry["track_id"]: (entry["plate"], None)
                                    for name, entry in confirmed.items()
                                    if entry["plate"] and entry != (saved_parking or {}).get(name)
                                }
                                record_reads("parking", parked_reads)
                                output = ROOT / "parking_state.json"
                                temporary = output.with_suffix(".tmp")
                                temporary.write_text(json.dumps(confirmed, indent=2, ensure_ascii=False),
                                                     encoding="utf-8")
                                temporary.replace(output)
                                saved_parking = confirmed
                        else:
                            parked = stabilize_plates(result, histories)
                except Exception as error:
                    print(f"Lỗi nhận diện: {error}", flush=True)
            if pending_upload and pending_upload.done():
                try:
                    pending_upload.result()
                except Exception as error:
                    print(f"Lỗi gửi ảnh server: {error}", flush=True)
                pending_upload = None
            upload_due = args.server_url and pending_upload is None and now >= next_upload
            if samples and (pending_scan is None or upload_due):
                ranked = sorted(samples, key=lambda sample: (sample[1], sample[0]), reverse=True)
                if pending_scan is None:
                    if args.tracking:
                        future = workers.submit(recognize, frame.copy(), model, ocr, polygons,
                                                class_ids, tracks, TRACK_PLATE_FORMATS[args.plate_format])
                    else:
                        frames = [frame.copy()]
                        if ranked[0][0] != now:
                            frames.append(ranked[0][2])
                        future = workers.submit(recognize_samples, frames, model, ocr, polygons, class_ids)
                    pending_scan = (future, polygons)
                if upload_due:
                    next_upload = now + UPLOAD_INTERVAL
                    pending_upload = workers.submit(upload_frame, args.server_url, ranked[0][2])
            bays = annotate(frame, polygons, parked)
            if args.gate_camera is not None:
                draw_text(bays, f"Camera bai: {args.camera}", (12, bays.shape[0] - 15))
                if gate_preview:
                    gate_view = gate_preview[-1].copy()
                    draw_text(gate_view, f"Camera cong: {args.gate_camera}", (12, 28))
                    cv2.imshow("Cong vao", gate_view)
            cv2.imshow(WINDOW, bays)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord("c"):
                editing = True
            ok, frame = camera.read()
            if not ok:
                parser.exit(1, "Mất tín hiệu camera.\n")
    finally:
        gate_stop.set()
        camera.release()
        cv2.destroyAllWindows()
        workers.shutdown(wait=True, cancel_futures=True)
        if gate_camera is not None:
            gate_camera.release()


if __name__ == "__main__":
    main()
