import base64
import cv2
import numpy as np
from flask import Flask, request, jsonify, render_template
from ultralytics import YOLO

app = Flask(__name__)

# 載入 YOLO 模型
model = YOLO("C:/Users/USER/OneDrive/桌面/yolov8_project/runs/segment/train9/weights/last.pt")

# 載入 Haar 模型
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")

# class map
class_map = {
    0: "almond eyes",
    1: "auspicious eye",
    2: "drooping eyes",
    3: "peach blossom eyes",
    4: "red phoenix eye",
    5: "willow eye"
}

def decode_image(images_data):
    try:
        header, encoded = images_data.split(',', 1)
        img_bytes = base64.b64decode(encoded)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        return image
    except Exception as e:
        print("圖片解碼錯誤：", e)
        return None

@app.route('/')
def home():
    return render_template('cover.html')

@app.route('/index')
def index():
    return render_template('index.html')

@app.route('/eyetype')
def eyetype():
    return render_template('eyetype.html')

@app.route('/api/recognize', methods=['POST'])
def recognize():
    data = request.get_json()
    if not data or 'images' not in data:
        return jsonify({"error": "請求中沒有圖片資料"}), 400

    img_base64 = data['images']
    img = decode_image(img_base64)
    if img is None:
        return jsonify({"error": "無法解碼圖片資料"}), 300

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    eyes = eye_cascade.detectMultiScale(gray)
    print(f"[眼睛偵測] 偵測到 {len(eyes)} 顆眼睛")

    best_result = "無法辨識"
    max_conf = -1.0  # 不用之前的結果，每次都重新比較

    for idx, (ex, ey, ew, eh) in enumerate(eyes):
        eye_img_color = img[ey:ey+eh, ex:ex+ew]

        # 轉灰階再轉回 BGR（模型要吃 3 channel）
        eye_gray = cv2.cvtColor(eye_img_color, cv2.COLOR_BGR2GRAY)
        eye_bgr = cv2.cvtColor(eye_gray, cv2.COLOR_GRAY2BGR)

        # 調整為 640x640
        resized_eye = cv2.resize(eye_bgr, (640, 640))

        # 跑 YOLO 模型
        results = model(resized_eye, conf=0.01, imgsz=640)

        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            boxes = results[0].boxes
            confidences = boxes.conf
            best_idx = confidences.argmax().item()
            class_id = int(boxes.cls[best_idx])
            confidence = float(confidences[best_idx])
            eye_type = class_map.get(class_id, "未知")

            print(f"[眼型辨識] 第 {idx+1} 顆 ➜ {eye_type}（信心值：{confidence:.2f}）")

            # 只保留當下信心值最高的結果
            if confidence > max_conf:
                max_conf = confidence
                best_result = eye_type
        else:
            print(f"[眼型辨識] 第 {idx+1} 顆 無法辨識")

    return jsonify({"result": best_result})

if __name__ == '__main__':
    app.run(debug=True)