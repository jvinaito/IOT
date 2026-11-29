# IOT

Mô hình bãi đỗ xe dùng hai camera trên Windows. Camera cổng quét toàn khung mỗi 5 giây. Camera bãi theo dõi các ô đỗ và đọc biển số xe.

## Cài đặt

Dùng Python 3.11 trên Windows.

```powershell
py -3.11 -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

Đặt trọng số YOLO tại `best.pt` và bộ nhận dạng PaddleOCR tại thư mục `PP-OCRv5_mobile_rec/` trong thư mục dự án.

## Chạy

```powershell
.\venv\Scripts\python.exe -X utf8 live.py --probe
.\venv\Scripts\python.exe -X utf8 dual_camera.py --gate-camera 0 --bay-camera 2
```

Thay chỉ số camera theo kết quả dò. Nhấn `Space` trong cửa sổ camera để quét cổng ngay, `C` để căn ô đỗ hoặc `Q` để thoát.

Để chạy thử bằng ảnh, đặt ảnh bãi và ảnh cổng lần lượt tại `Bai/1.jpg` và `Bai/2.jpg`, rồi chạy `python dual_camera.py --test-images` trong môi trường ảo.

Để mở dashboard, chạy lệnh sau trong cửa sổ PowerShell khác, rồi truy cập [dashboard cục bộ](http://127.0.0.1:8765).

```powershell
.\venv\Scripts\python.exe -X utf8 dashboard.py
```
