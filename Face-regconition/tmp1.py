import cv2
import numpy as np
import os
from face_detect import YOLOv8n_face  # Nhập lớp YOLOv8n_face từ file đã xây dựng
import argparse
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--modelpath', type=str, default='models/yolov8n-face.onnx', help="onnx filepath")
    parser.add_argument('--confThreshold', default=0.45, type=float, help='class confidence')
    parser.add_argument('--nmsThreshold', default=0.5, type=float, help='nms iou thresh')
    parser.add_argument('--rtspurl', type=str, default="rtsp://onvif1:onvif123@10.0.5.113:554/live/a5376af0-125b-4ae1-a6e7-6ed9ffb8f3a4", help="RTSP URL")
    args = parser.parse_args()

    YOLOv8_face_detector = YOLOv8n_face(args.modelpath, conf_thres=args.confThreshold, iou_thres=args.nmsThreshold)
    
    # Initialize video capture with RTSP URL
    # webcam = cv2.VideoCapture(args.rtspurl)
    webcam = cv2.VideoCapture(0)
    while webcam.isOpened():
        success, img = webcam.read()
        if not success:
            print("Không thể truy cập luồng video.")
            break
        
        # Detect objects
        boxes, scores, classids, kpts = YOLOv8_face_detector.detect(img)
        
        # Draw detections
        dstimg = YOLOv8_face_detector.draw_detections(img, boxes, scores, kpts)
        
        # Display the result
        winName = 'Deep learning face detection use OpenCV'
        cv2.namedWindow(winName, 0)
        cv2.imshow(winName, dstimg)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    webcam.release()
    cv2.destroyAllWindows()
