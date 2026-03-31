docker build -t thangnh/face_recognition .
docker run --name face_recognition $PWD: /home/workspace/face
python src/face_recognition_demo.py -i C:\Users\thang\Downloads\img\Thang --run_detector --allow_grow -fg C:\Users\thang\Downloads\database
python src/face_recognition_demo.py -i 0 --run_detector --allow_grow -fg C:\Users\thang\Downloads\Img\Thang --output_resolution 1280x720
python src/face_recognition_demo.py -i rtsp://onvif1:onvif123@10.0.5.113:554/live/a5376af0-125b-4ae1-a6e7-6ed9ffb8f3a4 -fg C:\Users\thang\Downloads\database --output_resolution 1280x720
python src/face_recognition_demo.py -i rtsp://onvif1:onvif123@10.0.5.113:554/live/a5376af0-125b-4ae1-a6e7-6ed9ffb8f3a4 -fg D:\Workspace\Intern\Face\Face-recognition-rebuild\database --output_resolution 1280x720

python src/face_recognition_demo.py -i C:\Users\thang\Downloads\img\Thang --run_detector -fg C:\Users\thang\Downloads\database
