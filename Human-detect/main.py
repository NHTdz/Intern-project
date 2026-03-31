from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO('models/yolov8s.onnx')  # Thay thế bằng mô hình mạnh hơn nếu cần

# Load video
camera_url = 'rtsp://onvif1:onvif123@10.0.5.113:554/live/a5376af0-125b-4ae1-a6e7-6ed9ffb8f3a4'
# cap = cv2.VideoCapture(camera_url)
cap = cv2.VideoCapture(camera_url)
# Kiểm tra nếu video mở thành công
if not cap.isOpened():
    print("Error: Could not open video.")
    exit()

# Đọc và xử lý các khung hình
while True:
    ret, frame = cap.read()
    if not ret:
        break
    
    # Phát hiện các đối tượng
    results = model(frame)
    
    # Vẽ bounding boxes và lọc kết quả
    for result in results[0].boxes:
        # result.cls chứa lớp của đối tượng
        class_id = int(result.cls[0].item())
        confidence = float(result.conf[0].item())
        
        # Kiểm tra lớp và độ tin cậy
        if class_id == 0:  # Chỉ giữ lại lớp người
            xyxy = result.xyxy[0].cpu().numpy()  # Chuyển đổi tensor thành numpy array sau khi di chuyển về CPU
            x1, y1, x2, y2 = map(int, xyxy)
            
            # Vẽ bounding box và tên lớp
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f'Person: {confidence:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Hiển thị khung hình
    cv2.imshow('frame', frame)
    if cv2.waitKey(25) & 0xFF == ord('q'):
        break

# Giải phóng tài nguyên
cap.release()
cv2.destroyAllWindows()
