import argparse
import sys
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter

import cv2


BASE = Path(__file__).resolve().parent
WIDTH, HEIGHT, CAMERA_FPS = 1280, 720, 15
BACKEND = {"win32": cv2.CAP_DSHOW, "linux": cv2.CAP_V4L2}.get(sys.platform, cv2.CAP_ANY)


class LatestFrame:
    def __init__(self, camera):
        self.camera = camera
        self.condition = Condition()
        self.frame = None
        self.sequence = 0
        self.stopped = False
        self.reader = Thread(target=self.capture, daemon=True)

    def capture(self):
        try:
            while not self.stopped:
                ok, frame = self.camera.read()
                if not ok:
                    break
                with self.condition:
                    self.frame = frame
                    self.sequence += 1
                    self.condition.notify()
        finally:
            with self.condition:
                self.stopped = True
                self.condition.notify_all()

    def read_after(self, sequence):
        with self.condition:
            self.condition.wait_for(
                lambda: self.sequence > sequence or self.stopped, timeout=5
            )
            if self.sequence == sequence:
                raise RuntimeError("Camera stopped delivering frames.")
            return self.sequence, self.frame

    def latest(self):
        with self.condition:
            return self.sequence, self.frame

    def close(self):
        self.stopped = True
        self.reader.join(timeout=1)


def set_camera_mode(camera, width, height, fps):
    camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    camera.set(cv2.CAP_PROP_FPS, fps)


def run_parking_preview(index):
    camera = cv2.VideoCapture(index, BACKEND)
    window = f"Parking - USB {index} | Q or Esc to close"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open parking camera index {index}.")
        set_camera_mode(camera, 640, 480, 10)
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, 480, 360)
        cv2.moveWindow(window, 750, 40)
        ok, frame = camera.read()
        if not ok:
            raise RuntimeError(f"Parking camera {index} did not deliver a frame.")
        height, width = frame.shape[:2]
        print(f"Parking camera {index} | {width}x{height} | preview", flush=True)
        while ok:
            cv2.imshow(window, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
            ok, frame = camera.read()
        else:
            raise RuntimeError(f"Parking camera {index} stopped delivering frames.")
    finally:
        camera.release()
        cv2.destroyAllWindows()


def run(args):
    import numpy as np
    import torch
    from ultralytics import YOLO

    cv2.setNumThreads(1)
    torch.set_num_threads(args.threads)
    if not args.weights.exists():
        raise RuntimeError(f"Weights file not found: {args.weights}")
    model = YOLO(str(args.weights), task="detect")
    print(f"Weights: {args.weights.resolve()}", flush=True)
    prediction_options = dict(imgsz=352, conf=args.conf, device="cpu", verbose=False)
    camera = cv2.VideoCapture(args.camera, BACKEND)
    frames = LatestFrame(camera)
    plate_ocr = None
    parking_frames = None
    gate_window = "USB camera | Q or Esc to quit"
    parking_window = f"Parking - USB {args.parking_camera} | Preview"
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera index {args.camera}.")

        set_camera_mode(camera, WIDTH, HEIGHT, CAMERA_FPS)
        width = int(camera.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(camera.get(cv2.CAP_PROP_FRAME_HEIGHT))
        camera_fps = camera.get(cv2.CAP_PROP_FPS)
        print(f"Camera {args.camera} | driver mode {width}x{height} @ {camera_fps:g} FPS")
        if (width, height) != (WIDTH, HEIGHT) or abs(camera_fps - CAMERA_FPS) > 0.5:
            print("Requested 1280x720 @ 15 FPS. Check the mode reported above.")

        warmup = np.zeros((height or HEIGHT, width or WIDTH, 3), dtype=np.uint8)
        model.predict(warmup, **prediction_options)
        if args.ocr:
            from plate_ocr import LivePlateOCR

            plate_ocr = LivePlateOCR(engine=args.ocr_engine, min_width=args.ocr_min_width)
            print(f"Plate OCR: {args.ocr_engine} | one letter and three digits", flush=True)
            if args.ocr_engine == "rapid":
                print(f"Minimum plate text width: {args.ocr_min_width} px", flush=True)
        if args.parking_camera is not None:
            parking = cv2.VideoCapture(args.parking_camera, BACKEND)
            parking_frames = LatestFrame(parking)
            if not parking.isOpened():
                raise RuntimeError(f"Cannot open parking camera index {args.parking_camera}.")
            set_camera_mode(parking, 640, 480, 10)
            parking_frames.reader.start()
            gate_window = f"Gate - USB {args.camera} | Q or Esc to quit"
            if not args.headless:
                cv2.namedWindow(gate_window, cv2.WINDOW_NORMAL)
                cv2.namedWindow(parking_window, cv2.WINDOW_NORMAL)
                cv2.resizeWindow(gate_window, 720, 405)
                cv2.resizeWindow(parking_window, 480, 360)
                cv2.moveWindow(gate_window, 10, 40)
                cv2.moveWindow(parking_window, 750, 40)
        elif not args.headless:
            gate_window = f"{args.view.title()} - USB {args.camera} | Q or Esc to close"
            cv2.namedWindow(gate_window, cv2.WINDOW_NORMAL)
            if args.view == "parking":
                cv2.resizeWindow(gate_window, 480, 270)
                cv2.moveWindow(gate_window, 750, 40)
            else:
                cv2.resizeWindow(gate_window, 720, 405)
                cv2.moveWindow(gate_window, 10, 40)
        frames.reader.start()
        sequence = processed = window_sequence = 0
        parking_sequence = 0
        last_detection = -args.detect_every
        inference_ms = 0.0
        window_start = perf_counter()
        camera_rate = detection_rate = 0.0
        while True:
            sequence, frame = frames.read_after(sequence)
            if parking_frames is not None:
                parking_next, parking_frame = parking_frames.latest()
                if parking_next > parking_sequence:
                    if parking_sequence == 0:
                        parking_height, parking_width = parking_frame.shape[:2]
                        print(f"Parking camera {args.parking_camera} | {parking_width}x{parking_height} | preview", flush=True)
                    parking_sequence = parking_next
                    if not args.headless:
                        cv2.imshow(parking_window, parking_frame)
            if sequence - last_detection >= args.detect_every:
                last_detection = sequence
                result = model.predict(frame, **prediction_options)[0]
                boxes = result.boxes.xyxy.tolist() if plate_ocr is not None else []
                plates = plate_ocr.update(frame, boxes) if plate_ocr is not None else []
                processed += 1
                inference_ms += result.speed["inference"]
            elapsed = perf_counter() - window_start
            if elapsed >= 1:
                camera_rate = (sequence - window_sequence) / elapsed
                detection_rate = processed / elapsed
                average_ms = inference_ms / max(1, processed)
                print(
                    f"Cars {len(result.boxes)} | camera {camera_rate:.1f} FPS | "
                    f"detect {detection_rate:.1f} FPS | {average_ms:.1f} ms avg inference"
                    + (" | Plates: " + ", ".join(
                        plate or plate_ocr.status(track_id) for track_id, plate in plates
                       )
                       if plates else ""),
                    flush=True,
                )
                window_start = perf_counter()
                window_sequence = sequence
                processed = 0
                inference_ms = 0.0

            if not args.headless:
                annotated = result.plot(img=frame, line_width=2)
                for box, (track_id, plate) in zip(boxes, plates):
                    x1, _, _, y2 = map(int, box)
                    label_y = min(annotated.shape[0] - 8, y2 + 22)
                    label = f"#{track_id} {plate or plate_ocr.status(track_id)}"
                    cv2.putText(annotated, label, (x1, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
                    cv2.putText(annotated, label, (x1, label_y),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
                cv2.putText(
                    annotated, f"Cars {len(result.boxes)} | Cam {camera_rate:.1f} | YOLO {detection_rate:.1f} FPS",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 230, 30), 2,
                )
                cv2.imshow(gate_window, annotated)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27) or cv2.getWindowProperty(gate_window, cv2.WND_PROP_VISIBLE) < 1:
                    break
    finally:
        if parking_frames is not None:
            if parking_frames.reader.ident is not None:
                parking_frames.close()
            parking_frames.camera.release()
        if frames.reader.ident is not None:
            frames.close()
        camera.release()
        if not args.headless:
            cv2.destroyAllWindows()
        if plate_ocr is not None:
            plate_ocr.close()


def main():
    parser = argparse.ArgumentParser(description="Detect cars from a USB camera.")
    parser.add_argument("--camera", type=int, default=0, help="USB camera index")
    parser.add_argument("--parking-camera", type=int, help="Second USB camera for parking preview")
    parser.add_argument("--parking-only", action="store_true", help="Open only the selected camera as a parking preview")
    parser.add_argument("--view", choices=("gate", "parking"), default="gate",
                        help="Title and position for the detection window")
    parser.add_argument("--weights", type=Path, default=BASE / "weights" / "toy_cars_epoch4_best.pt")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--conf", type=float, default=0.70, help="Minimum confidence")
    parser.add_argument("--headless", action="store_true", help="Disable preview")
    parser.add_argument("--ocr", action="store_true", help="Read toy-car plate labels")
    parser.add_argument("--ocr-engine", choices=("tesseract", "rapid"), default="tesseract")
    parser.add_argument("--ocr-min-width", type=int, default=80,
                        help="Minimum RapidOCR text width in camera pixels")
    parser.add_argument("--detect-every", type=int, default=1, help="Camera frames between YOLO updates")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.parking_camera == args.camera:
        parser.error("--parking-camera must be different from --camera")
    if args.detect_every < 1:
        parser.error("--detect-every must be at least 1")
    if args.ocr_min_width < 1:
        parser.error("--ocr-min-width must be at least 1")
    if not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")
    try:
        if args.parking_only:
            run_parking_preview(args.camera)
        else:
            run(args)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
