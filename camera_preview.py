import os
from pathlib import Path
from time import time


PREVIEW_DIR = Path(__file__).with_name(".camera_preview")
CAMERAS = ("gate", "bay")
MAX_FRAME_AGE = 4.0


def publish_previews(frames, directory=PREVIEW_DIR):
    import cv2

    directory.mkdir(exist_ok=True)
    for name in CAMERAS:
        frame = frames[name]
        height, width = frame.shape[:2]
        scale = min(1.0, 640 / max(height, width))
        if scale < 1:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            continue
        destination = directory / f"{name}.jpg"
        pending = destination.with_suffix(f".{os.getpid()}.tmp")
        pending.write_bytes(jpeg.tobytes())
        try:
            pending.replace(destination)
        except PermissionError:
            # A Windows reader can briefly hold the previous JPEG open.
            pending.unlink(missing_ok=True)


def read_preview(name, directory=PREVIEW_DIR):
    if name not in CAMERAS:
        return None
    try:
        with (directory / f"{name}.jpg").open("rb") as frame:
            if time() - os.fstat(frame.fileno()).st_mtime <= MAX_FRAME_AGE:
                return frame.read()
    except (FileNotFoundError, PermissionError):
        pass
    return None
