import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
from PIL import Image, ImageOps


TESSDATA = Path(__file__).resolve().parent / "weights" / "tessdata"
RAPID_MODEL = TESSDATA.parent / "en_PP-OCRv5_rec_mobile.onnx"
PLATE = re.compile(r"[A-Z][0-9]{3}")


def plate_regions(frame, box):
    """Take both ends of the car from the original camera frame."""
    x1, y1, x2, y2 = map(float, box)
    width, height = x2 - x1, y2 - y1
    if width < 16 or height < 16:
        return
    horizontal = width >= height
    left = max(0, int(x1 - 0.08 * width))
    right = min(frame.shape[1], round(x2 + 0.08 * width))
    top = max(0, int(y1 - 0.08 * height))
    bottom = min(frame.shape[0], round(y2 + 0.08 * height))
    if horizontal:
        yield frame[top:bottom, left:round(x1 + 0.39 * width)], (1, 3)
        yield frame[top:bottom, round(x2 - 0.39 * width):right], (3, 1)
    else:
        yield frame[top:round(y1 + 0.39 * height), left:right], (0, 2)
        yield frame[round(y2 - 0.39 * height):bottom, left:right], (2, 0)


def plate_lines(frame, box):
    for crop, rotations in plate_regions(frame, box):
        if not crop.size:
            continue
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        scale = min(3.0, 360 / max(gray.shape))
        method = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        size = (max(1, round(gray.shape[1] * scale)), max(1, round(gray.shape[0] * scale)))
        gray = cv2.resize(gray, size, interpolation=method)
        for rotation in rotations:
            oriented = np.ascontiguousarray(np.rot90(gray, rotation))
            for line in text_regions(oriented):
                yield line, scale


class PlateReader:
    def __init__(self):
        try:
            from tesserocr import PSM, PyTessBaseAPI

            self.api = PyTessBaseAPI(path=str(TESSDATA), lang="eng", psm=PSM.SINGLE_WORD)
        except (ImportError, RuntimeError) as error:
            raise RuntimeError(
                "OCR needs tesserocr and weights/tessdata/eng.traineddata."
            ) from error
        self.api.SetVariable("tessedit_char_whitelist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")

    def close(self):
        self.api.End()

    def read(self, frame, box):
        scores = {}
        for line, _ in plate_lines(frame, box):
            image = ImageOps.expand(Image.fromarray(line), border=10, fill=255)
            self.api.SetImage(image)
            token = self.api.GetUTF8Text().strip()
            confidence = self.api.MeanTextConf()
            if PLATE.fullmatch(token) and confidence >= 55:
                scores[token] = max(scores.get(token, 0), confidence)
        if not scores:
            return None
        return max(scores, key=scores.get)


class RapidPlateReader:
    def __init__(self, min_width):
        self.min_width = min_width
        try:
            import onnxruntime
            from rapidocr import EngineType, LangRec, ModelType, OCRVersion, RapidOCR
        except ImportError as error:
            raise RuntimeError("RapidOCR needs rapidocr and onnxruntime.") from error
        if not RAPID_MODEL.is_file():
            raise RuntimeError(f"OCR model not found: {RAPID_MODEL}")
        self.engine = RapidOCR(params={
            "Global.use_det": False,
            "Global.use_cls": False,
            "Global.use_preprocess_img": False,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.lang_type": LangRec.EN,
            "Rec.ocr_version": OCRVersion.PPOCRV5,
            "Rec.model_type": ModelType.MOBILE,
            "Rec.model_path": str(RAPID_MODEL),
            "EngineConfig.onnxruntime.intra_op_num_threads": 1,
            "EngineConfig.onnxruntime.inter_op_num_threads": 1,
        })
        self.engine(np.full((32, 96, 3), 255, dtype=np.uint8))

    def close(self):
        self.engine = None

    def read(self, frame, box):
        best_text, best_score = None, 0.65
        status = "No text region"
        for line, scale in plate_lines(frame, box):
            width = round(line.shape[1] / scale)
            if width < self.min_width:
                if status == "No text region":
                    status = "Too small"
                continue
            height = max(1, round(line.shape[0] / scale))
            sample = cv2.resize(line, (width, height), interpolation=cv2.INTER_LINEAR)
            if cv2.Laplacian(sample, cv2.CV_32F).var() < 70:
                if status in ("No text region", "Too small"):
                    status = "Blurry"
                continue
            status = "Reading"
            result = self.engine(cv2.cvtColor(line, cv2.COLOR_GRAY2BGR))
            for token, score in zip(result.txts or (), result.scores or ()):
                token = "".join(token.upper().split())
                if PLATE.fullmatch(token) and score >= best_score:
                    best_text, best_score = token, score
        return status, best_text


@dataclass
class CarTrack:
    box: tuple
    seen_at: float
    next_read: float = 0.0
    candidate: str | None = None
    plate: str | None = None
    stable_frames: int = 1
    votes: list[str | None] = field(default_factory=list)
    status: str = "Hold still"


def intersection_over_union(a, b):
    x1, y1, x2, y2 = a
    ax1, ay1, ax2, ay2 = b
    intersection = max(0, min(x2, ax2) - max(x1, ax1)) * max(
        0, min(y2, ay2) - max(y1, ay1)
    )
    union = (x2 - x1) * (y2 - y1) + (ax2 - ax1) * (ay2 - ay1) - intersection
    return intersection / union if union else 0


class LivePlateOCR:
    def __init__(self, engine="tesseract", min_width=80):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="plate-ocr")
        self.tracks = {}
        self.next_id = 1
        self.pending = None
        self.rapid = engine == "rapid"
        try:
            if self.rapid:
                self.reader = self.executor.submit(RapidPlateReader, min_width).result()
            else:
                self.reader = self.executor.submit(PlateReader).result()
        except Exception:
            self.executor.shutdown()
            raise

    def close(self):
        self.executor.submit(self.reader.close).result()
        self.executor.shutdown()

    def update(self, frame, boxes):
        now = monotonic()
        self.tracks = {
            track_id: track for track_id, track in self.tracks.items()
            if now - track.seen_at <= 1.0
        }
        if self.pending is not None:
            track_id, future = self.pending
            if future.done():
                result = future.result()
                track = self.tracks.get(track_id)
                if track is not None:
                    if self.rapid:
                        track.status, text = result
                        if track.status == "Reading":
                            track.votes.append(text)
                            track.status = f"OCR {len(track.votes)}/3" if text else "No valid code"
                        if len(track.votes) == 3:
                            for plate, count in Counter(track.votes).items():
                                if plate and count >= 2:
                                    track.plate = plate
                            if not track.plate:
                                track.status = "Retry OCR"
                            track.votes.clear()
                    else:
                        if result and result == track.candidate:
                            track.plate = result
                        track.candidate = result
                self.pending = None

        boxes = [tuple(box) for box in boxes]
        matches = sorted(
            (intersection_over_union(box, track.box), index, track_id)
            for index, box in enumerate(boxes)
            for track_id, track in self.tracks.items()
        )
        assigned = {}
        used = set()
        for overlap, index, track_id in reversed(matches):
            if overlap < 0.35:
                break
            if index not in assigned and track_id not in used:
                assigned[index] = track_id
                used.add(track_id)

        visible = []
        for index, box in enumerate(boxes):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self.next_id
                self.next_id += 1
                self.tracks[track_id] = CarTrack(box, now)
            track = self.tracks[track_id]
            if index in assigned:
                stable = intersection_over_union(box, track.box) >= 0.75
                track.stable_frames = track.stable_frames + 1 if stable else 1
            track.box = box
            track.seen_at = now
            visible.append((track_id, track))

        ready = [(track.next_read, track_id) for track_id, track in visible
                 if not track.plate and track.next_read <= now
                 and (not self.rapid or track.stable_frames >= 3)]
        if self.pending is None and ready:
            _, track_id = min(ready)
            track = self.tracks[track_id]
            track.next_read = now + 0.65
            self.pending = (track_id, self.executor.submit(self.reader.read, frame, track.box))
        return [(track_id, track.plate) for track_id, track in visible]

    def status(self, track_id):
        track = self.tracks[track_id]
        if not self.rapid:
            return "Plate: ?"
        if track.stable_frames < 3:
            return "Hold still"
        return track.status


def text_regions(gray):
    height, width = gray.shape
    mask = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 10
    )
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    glyphs = sorted(
        (int(x), int(y), int(w), int(h))
        for x, y, w, h, area in stats[1:]
        if 9 <= h <= height * 0.34 and 0.16 <= w / h <= 1.65 and area >= w * h * 0.10
    )
    candidates = []
    for x, y, w, h in glyphs:
        aligned = [
            (next_x, next_y, next_w, next_h)
            for next_x, next_y, next_w, next_h in glyphs
            if x + w * 0.5 < next_x <= x + h * 5
            and abs((next_y + next_h * 0.5) - (y + h * 0.5)) <= h * 0.55
            and 0.55 <= next_h / h <= 1.65
        ]
        if len(aligned) < 3:
            continue
        group = [(x, y, w, h), *aligned[:3]]
        gaps = [b[0] - a[0] - a[2] for a, b in zip(group, group[1:])]
        if any(gap < -h * 0.2 or gap > h * 0.8 for gap in gaps):
            continue
        left = max(0, x - 2)
        top = max(0, min(item[1] for item in group) - 2)
        right = min(width, max(item[0] + item[2] for item in group) + 2)
        bottom = min(height, max(item[1] + item[3] for item in group) + 2)
        candidates.append((max(gaps) - min(gaps), gray[top:bottom, left:right]))
    for _, line in sorted(candidates, key=lambda item: item[0])[:5]:
        yield line
