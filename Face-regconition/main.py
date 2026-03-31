import cv2
import numpy as np
import onnxruntime as ort
from face_detect import YOLOv8n_face  # Lớp YOLOv8n_face dùng để phát hiện khuôn mặt
from scipy.spatial.distance import cosine
import os
import argparse
class ArcFaceEmbedding:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, face_image):
        input_image = cv2.resize(face_image, (112, 112))  # Kích thước đầu vào của ArcFace
        input_image = input_image.astype(np.float32) / 255.0
        input_image = np.transpose(input_image, (2, 0, 1))
        input_image = np.expand_dims(input_image, axis=0)

        embeddings = self.session.run([self.output_name], {self.input_name: input_image})[0]
        return embeddings[0]

def load_embeddings(embeddings_dir):
    embeddings_data = {}
    for file in os.listdir(embeddings_dir):
        if file.endswith('.npy'):
            name = file.split('_embeddings.npy')[0]
            embeddings = np.load(os.path.join(embeddings_dir, file))
            embeddings_data[name] = embeddings
    return embeddings_data

def recognize_face(embedding, known_embeddings, threshold=0.4):
    best_match = None
    best_score = float('inf')
    for name, embeddings in known_embeddings.items():
        for known_embedding in embeddings:
            score = cosine(embedding, known_embedding)
            if score < best_score:
                best_score = score
                best_match = name
                
    if best_score < threshold:
        return best_match, best_score
    else:
        return 'Unknown', best_score


def process_camera(rtsp_url, yolo, arcface, known_embeddings_dir):
    
    # Load known embeddings
    known_embeddings = load_embeddings(known_embeddings_dir)
    
    cap = cv2.VideoCapture(rtsp_url)
    # cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print(f"Cannot open camera stream: {rtsp_url}")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        # Phát hiện khuôn mặt
        bboxes, confidences, classids, landmarks = yolo.detect(frame)
        
        for i, bbox in enumerate(bboxes):
            face_image = yolo.crop_face(frame, bboxes)
            if face_image.size == 0:
                continue

            # Tính toán embedding cho khuôn mặt
            embedding = arcface.get_embedding(face_image)

            # Nhận diện khuôn mặt
            name, score = recognize_face(embedding, known_embeddings)
            # Vẽ khung và in tên với điểm số nhận diện
            yolo.draw_detections_after(frame, bboxes, name, score)
        
        cv2.imshow("Camera Stream", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--yolomodelpath', type=str, default='models/yolov8n-face.onnx', help="onnx filepath")
    parser.add_argument('--facemodelpath', type=str, default='models/arcface.onnx', help="onnx filepath")
    parser.add_argument('--confThreshold', default=0.45, type=float, help='class confidence')
    parser.add_argument('--nmsThreshold', default=0.5, type=float, help='nms iou thresh')
    parser.add_argument('--imagepath', type=str, default='C:/Users/thang/Downloads/Trung/photo_2_2024-09-11_23-57-30.jpg', help="Path to the input image")
    parser.add_argument('--rtsp_url', type=str, default='rtsp://onvif1:onvif123@10.0.5.113:554/live/a5376af0-125b-4ae1-a6e7-6ed9ffb8f3a4', help='cam url')
    args = parser.parse_args()
    YOLOv8_face_detector = YOLOv8n_face(args.yolomodelpath, conf_thres=args.confThreshold, iou_thres=args.nmsThreshold)
    Arc_face_regco = ArcFaceEmbedding(args.facemodelpath)

    # Đường dẫn đến các mô hình và embeddings đã biết
    

    known_embeddings_dir = 'embeddings/'  # Thư mục chứa các embeddings đã lưu

    # Chạy chương trình với camera
    process_camera(args.rtsp_url, YOLOv8_face_detector, Arc_face_regco, known_embeddings_dir)
