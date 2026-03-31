from ultralytics import YOLO

# Tải mô hình YOLOv8
model = YOLO('yolov8s.pt')

# Xuất mô hình YOLOv8 sang định dạng ONNX và lưu lại tệp
model.export(format='onnx')
