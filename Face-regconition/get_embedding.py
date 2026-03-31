import cv2
import numpy as np
import os
import onnxruntime as ort
from face_detect import YOLOv8n_face  # Nhập lớp YOLOv8n_face từ file đã xây dựng
import argparse
import os
class ArcFaceEmbedding:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(model_path)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def get_embedding(self, face_image):
        # Resize ảnh khuôn mặt đã crop thành kích thước chuẩn 112x112 cho ArcFace
        input_image = cv2.resize(face_image, (112, 112))  # Kích thước đầu vào của ArcFace
        input_image = input_image.astype(np.float32) / 255.0
        input_image = np.transpose(input_image, (2, 0, 1))  # Chuyển đổi kênh thành (C, H, W)
        input_image = np.expand_dims(input_image, axis=0)  # Thêm batch size

        # Lấy embedding từ ArcFace
        embeddings = self.session.run([self.output_name], {self.input_name: input_image})[0]
        return embeddings[0]


def process_directory(image_dir, yolo, arcface, name, output_dir):
    # Khởi tạo mô hình YOLOv8n_face và ArcFaceEmbedding
    # yolo = YOLOv8n_face(model_path=yolo_model_path)
    # arcface = ArcFaceEmbedding(model_path=arcface_model_path)

    embeddings_list = []

    # Duyệt qua tất cả các ảnh trong thư mục
    for filename in os.listdir(image_dir):
        image_path = os.path.join(image_dir, filename)
        if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"Cannot read image: {image_path}")
            continue

        # Phát hiện khuôn mặt trong ảnh
        bboxes, confidences, classids, landmarks = yolo.detect(image)
        
        # Cắt khuôn mặt dựa trên bounding box
        # face_image = yolo.crop_face(image, bboxes)
        
        # result_dir = 'cropped_faces/'
        # os.makedirs(result_dir, exist_ok=True)

        for idx, bbox in enumerate(bboxes):
            face_image = yolo.crop_face(image, bboxes)

            # # Create a unique filename for each cropped face image
            # result_image_path = os.path.join(result_dir, f'{os.path.splitext(filename)[0]}_face_{idx}.jpg')

            # # Save the cropped face image
            # cv2.imwrite(result_image_path, face_image)
            # print(f"Detection result saved to {result_image_path}")
        
        
            # Lấy embedding từ khuôn mặt đã cắt
            embedding = arcface.get_embedding(face_image)
            embeddings_list.append(embedding)

    # Lưu các embeddings vào file .npy
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    output_file = os.path.join(output_dir, f"{name}_embeddings.npy")
    np.save(output_file, np.array(embeddings_list))
    print(f"Embeddings for {name} saved to {output_file}")
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--yolomodelpath', type=str, default='models/yolov8n-face.onnx', help="onnx filepath")
    parser.add_argument('--facemodelpath', type=str, default='models/arcface.onnx', help="onnx filepath")
    parser.add_argument('--confThreshold', default=0.45, type=float, help='class confidence')
    parser.add_argument('--nmsThreshold', default=0.5, type=float, help='nms iou thresh')
    parser.add_argument('--imagepath', type=str, default='C:/Users/thang/Downloads/Trung/photo_2_2024-09-11_23-57-30.jpg', help="Path to the input image")
    args = parser.parse_args()
    YOLOv8_face_detector = YOLOv8n_face(args.yolomodelpath, conf_thres=args.confThreshold, iou_thres=args.nmsThreshold)
    Arc_face_regco = ArcFaceEmbedding(args.facemodelpath)



    # Nhập các tham số từ người dùng
    image_dir = input('Nhập đường dẫn tới thư mục chứa ảnh: ')
    name = input('Nhập tên người: ')

    # Đường dẫn mặc định tới các mô hình và thư mục đầu ra
    output_dir = 'embeddings/'

    # Gọi hàm xử lý thư mục
    process_directory(image_dir, YOLOv8_face_detector, Arc_face_regco, name, output_dir)
