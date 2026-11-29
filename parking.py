import json
from pathlib import Path

import cv2


def read_image(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Không đọc được ảnh {path}")
    return image


def prepare_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (21, 21), 0)


class ParkingMonitor:
    def __init__(self, empty_frame, spots):
        self.background = prepare_frame(empty_frame)
        height, width = self.background.shape
        if not isinstance(spots, dict) or not spots:
            raise ValueError("Cần khai báo ít nhất một ô đỗ trong JSON")
        for name, bounds in spots.items():
            if (not isinstance(bounds, list) or len(bounds) != 4
                    or any(type(value) is not int for value in bounds)):
                raise ValueError(f"Ô {name} cần tọa độ [x, y, rộng, cao] dạng số nguyên")
            x, y, w, h = bounds
            if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
                raise ValueError(f"Ô {name} nằm ngoài ảnh nền hoặc có kích thước không hợp lệ")
        self.spots = spots

    def inspect(self, frame):
        if frame.shape[:2] != self.background.shape:
            raise ValueError("Ảnh nền và khung hình bãi xe phải cùng kích thước")

        difference = cv2.absdiff(self.background, prepare_frame(frame))
        _, changed = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)
        annotated = frame.copy()
        occupied = 0
        for name, (x, y, w, h) in self.spots.items():
            changed_ratio = cv2.countNonZero(changed[y:y + h, x:x + w]) / (w * h)
            has_car = changed_ratio >= 0.15
            occupied += has_car
            color = (0, 0, 255) if has_car else (0, 255, 0)
            status = "OCCUPIED" if has_car else "FREE"
            cv2.rectangle(annotated, (x, y), (x + w - 1, y + h - 1), color, 2)
            cv2.putText(annotated, f"{name}: {status}", (x, max(20, y - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        total = len(self.spots)
        free = total - occupied
        cv2.putText(annotated, f"Free: {free}/{total} | Occupied: {occupied}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        return annotated, free, occupied


def run_parking(args):
    empty_frame = read_image(args.parking_empty)
    spots = json.loads(Path(args.parking_spots).read_text(encoding="utf-8-sig"))
    monitor = ParkingMonitor(empty_frame, spots)

    if args.parking_image:
        result, free, occupied = monitor.inspect(read_image(args.parking_image))
        if not cv2.imwrite("ket_qua_bai_xe.jpg", result):
            raise ValueError("Không lưu được ket_qua_bai_xe.jpg")
        print(f"Bãi xe: {free} chỗ trống, {occupied} chỗ có xe. Xem ket_qua_bai_xe.jpg.")
        return

    camera = cv2.VideoCapture(args.parking_camera)
    window = "Bai do xe"
    window_open = False
    try:
        if not camera.isOpened():
            raise ValueError(f"Không mở được camera {args.parking_camera}")
        height, width = empty_frame.shape[:2]
        camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        while True:
            ok, frame = camera.read()
            if not ok:
                raise ValueError("Không đọc được khung hình từ camera bãi xe")
            result, _, _ = monitor.inspect(frame)
            cv2.imshow(window, result)
            window_open = True
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        if window_open:
            cv2.destroyAllWindows()
