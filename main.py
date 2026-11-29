import argparse

import cv2
from ultralytics import YOLO
from paddleocr import TextRecognition
from parking import read_image, run_parking

parser = argparse.ArgumentParser(description="Đọc biển số và đếm chỗ đỗ xe")
parser.add_argument("--plate-image", default="test.jpg", help="Ảnh xe để đọc biển số")
parking_source = parser.add_mutually_exclusive_group()
parking_source.add_argument("--parking-image", help="Ảnh hiện tại của bãi xe")
parking_source.add_argument("--parking-camera", type=int, help="Chỉ số camera bãi xe")
parser.add_argument("--parking-empty", help="Ảnh nền khi toàn bộ ô đỗ trống")
parser.add_argument("--parking-spots", help="Tệp JSON khai báo tọa độ ô đỗ")
args = parser.parse_args()
parking_enabled = args.parking_image is not None or args.parking_camera is not None
if parking_enabled and not (args.parking_empty and args.parking_spots):
    parser.error("Cần --parking-empty và --parking-spots để đếm chỗ đỗ")
if not parking_enabled and (args.parking_empty or args.parking_spots):
    parser.error("Cần chọn --parking-image hoặc --parking-camera")

# 1. Nạp model YOLOv8 tìm xe và biển số
yolo_model = YOLO("best.pt")

# 2. Nạp đúng model PP-OCRv5_mobile_rec (chỉ dùng phần đọc chữ vì YOLO đã cắt biển số)
ocr_model = TextRecognition(
    model_name="PP-OCRv5_mobile_rec",
    model_dir="./PP-OCRv5_mobile_rec"
)

# 3. Đọc ảnh đầu vào
try:
    img = read_image(args.plate_image)
except ValueError as error:
    parser.exit(1, f"{error}\n")

annotated = img.copy()

# 4. Cho YOLO quét tìm vật thể
boxes = [box for result in yolo_model(img) for box in result.boxes]
car_bounds = [box.xyxy[0].tolist() for box in boxes
              if yolo_model.names[int(box.cls.item())] == "Car"]
plate_class = next(class_id for class_id, name in yolo_model.names.items()
                   if name == "License_plate")

# Nếu chưa thấy biển, quét lại ở độ phân giải cao hơn và chỉ giữ biển nằm trong khung xe.
if car_bounds and not any(int(box.cls.item()) == plate_class for box in boxes):
    for result in yolo_model(img, imgsz=960, conf=0.09, classes=[plate_class]):
        for box in result.boxes:
            left, top, right, bottom = box.xyxy[0].tolist()
            if any(x1 <= left and y1 <= top and right <= x2 and bottom <= y2
                   for x1, y1, x2, y2 in car_bounds):
                boxes.append(box)

for box in boxes:
    cls_id = int(box.cls[0])
    cls_name = yolo_model.names[cls_id]
    conf = float(box.conf[0])
    x1, y1, x2, y2 = map(int, box.xyxy[0])

    # Vẽ khung xanh quanh vật thể tìm được
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(annotated, f"{cls_name} {conf:.2f}", (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # Nếu là biển số thì cắt riêng ra và đưa cho PP-OCRv5 đọc chữ
    if cls_name == "License_plate":
        plate_crop = img[y1:y2, x1:x2]
        ocr_output = ocr_model.predict(input=plate_crop)
        
        for res in ocr_output:
            text = res.get("rec_text", "")
            score = res.get("rec_score", 0.0)
            print(f"--> BIỂN SỐ ĐỌC ĐƯỢC: {text} (Độ tin cậy: {score:.2f})")
            
            # Vẽ chữ biển số đọc được lên ảnh kết quả
            cv2.putText(annotated, f"{text}", (x1, y2 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

# Lưu ảnh kết quả
cv2.imwrite("ket_qua.jpg", annotated)
print("Hoàn tất! Mở file ket_qua.jpg trong thư mục D:\\IOT để xem.")

if parking_enabled:
    try:
        run_parking(args)
    except (ValueError, OSError, cv2.error) as error:
        parser.exit(1, f"Lỗi đếm chỗ đỗ: {error}\n")
