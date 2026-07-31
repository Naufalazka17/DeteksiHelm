import cv2
import os
import time
from flask import Flask, render_template, Response, request, jsonify, send_from_directory
from ultralytics import YOLO

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Load model best.pt
model = YOLO('best.pt')

# --- REAL-TIME CAMERA STREAM (Khusus Lokal) ---
def gen_frames():
    """
    Catatan: Fitur real-time ini hanya akan memunculkan gambar jika 
    dijalankan di laptop (lokal). Jika di-deploy ke server cloud (Render), 
    kamera tidak akan terbaca karena server tidak memiliki hardware webcam.
    """
    camera = cv2.VideoCapture(0)
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            results = model(frame)
            annotated_frame = results[0].plot()
            
            ret, buffer = cv2.imencode('.jpg', annotated_frame)
            frame_bytes = buffer.tobytes()
            
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
    if camera.isOpened():
        camera.release()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict_image', methods=['POST'])
def predict_image():
    if 'image' not in request.files:
        return jsonify({'error': 'Tidak ada file gambar'}), 400
    
    file = request.files['image']
    conf_threshold = float(request.form.get('conf', 0.25))
    
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"input_{int(time.time())}.jpg")
    file.save(filepath)

    # Deteksi YOLO dengan pengaturan confidence
    results = model(filepath, conf=conf_threshold)
    res_plotted = results[0].plot()

    output_filename = f"pred_{int(time.time())}.jpg"
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
    cv2.imwrite(output_path, res_plotted)

    return jsonify({'result_url': f'/uploads/{output_filename}'})

@app.route('/predict_video', methods=['POST'])
def predict_video():
    if 'video' not in request.files:
        return jsonify({'error': 'Tidak ada file video'}), 400
    
    file = request.files['video']
    conf_threshold = float(request.form.get('conf', 0.25))
    
    input_path = os.path.join(app.config['UPLOAD_FOLDER'], f"input_vid_{int(time.time())}.mp4")
    file.save(input_path)

    cap = cv2.VideoCapture(input_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 24

    output_filename = f"pred_vid_{int(time.time())}.mp4"
    output_path = os.path.join(app.config['UPLOAD_FOLDER'], output_filename)
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        # Deteksi YOLO dengan pengaturan confidence per frame
        results = model(frame, conf=conf_threshold)
        annotated = results[0].plot()
        out.write(annotated)

    cap.release()
    out.release()

    return jsonify({'result_url': f'/uploads/{output_filename}'})

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)