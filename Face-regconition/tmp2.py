import cv2
import os
import argparse
from face_detect import YOLOv8n_face  # Import the YOLOv8n_face class from your file

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--modelpath', type=str, default='models/yolov8n-face.onnx', help="onnx filepath")
    parser.add_argument('--confThreshold', default=0.45, type=float, help='class confidence')
    parser.add_argument('--nmsThreshold', default=0.5, type=float, help='nms iou thresh')
    parser.add_argument('--imagepath', type=str, default='C:/Users/thang/Downloads/Trung/photo_2_2024-09-11_23-57-30.jpg', help="Path to the input image")
    args = parser.parse_args()

    # Initialize the YOLOv8 face detector
    YOLOv8_face_detector = YOLOv8n_face(args.modelpath, conf_thres=args.confThreshold, iou_thres=args.nmsThreshold)

    # Read the image
    img = cv2.imread(args.imagepath)
    if img is None:
        print(f"Cannot read image from {args.imagepath}")
        exit()

    # Detect objects (faces)
    boxes, scores, classids, kpts = YOLOv8_face_detector.detect(img)
    # Draw detections on the image
    dstimg = YOLOv8_face_detector.draw_detections(img, boxes, scores, kpts)
    cropimg = YOLOv8_face_detector.crop_face(img, boxes)
    # Display the result
    winName = 'Face detection result'
    cv2.namedWindow(winName, 0)
    cv2.imshow(winName, cropimg)
    
    # Save the result image if desired
    result_image_path = 'output_image.jpg'
    cv2.imwrite(result_image_path, cropimg)
    print(f"Detection result saved to {result_image_path}")

    cv2.waitKey(0)  # Wait for a key press to close the window
    cv2.destroyAllWindows()
