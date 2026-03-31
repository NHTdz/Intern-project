import onnxruntime as ort

# Kiểm tra providers hiện tại
session = ort.InferenceSession('weights/yolov8n-face.onnx')
print("Providers:", session.get_providers())
