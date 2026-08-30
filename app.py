from flask import Flask, render_template, request, Response, jsonify
import cv2
import yt_dlp
from ultralytics import YOLO
import supervision as sv
import numpy as np
import os
import threading

# --- Flask App Initialization ---
app = Flask(__name__)

# --- DEBUGGING: Check paths ---
print("--- Starting Debug ---")
print(f"Flask App Root Path: {app.root_path}")
templates_folder = os.path.join(app.root_path, 'templates')
index_file = os.path.join(templates_folder, 'index.html')
print(f"Expected Templates Folder: {templates_folder}")
print(f"Does Templates Folder Exist? -> {os.path.exists(templates_folder)}")
print(f"Expected index.html Path: {index_file}")
print(f"Does index.html Exist? -> {os.path.exists(index_file)}")
print("--- End Debug ---")
# --- END DEBUGGING ---


# --- Configurations ---
VIDEO_DIR = "downloaded_videos"
os.makedirs(VIDEO_DIR, exist_ok=True)
app.config['UPLOAD_FOLDER'] = VIDEO_DIR

# --- Global variable to hold the model ---
model = None

def load_model():
    """Loads the YOLOv8 model into the global variable."""
    global model
    if model is None:
        print("Loading YOLOv8 model...")
        try:
            model = YOLO("yolov8n.pt")
            print("Model loaded successfully.")
        except Exception as e:
            print(f"Fatal error loading YOLO model: {e}")
            os._exit(1)

# --- Model Constants ---
CLASS_NAMES_DICT = {}
ANIMAL_CLASS_IDS = []
box_annotator = sv.BoxAnnotator(thickness=2)
label_annotator = sv.LabelAnnotator(text_thickness=1, text_scale=0.5)

def setup_model_constants():
    """Sets up constants derived from the loaded model."""
    global CLASS_NAMES_DICT, ANIMAL_CLASS_IDS
    CLASS_NAMES_DICT = model.model.names
    ANIMAL_CLASSES = ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']
    ANIMAL_CLASS_IDS = [k for k, v in CLASS_NAMES_DICT.items() if v in ANIMAL_CLASSES]

# --- Core Processing Function ---
def process_frame(frame: np.ndarray) -> np.ndarray:
    """Performs animal detection on a single frame."""
    results = model(frame, verbose=False)[0]
    detections = sv.Detections.from_ultralytics(results)
    
    mask = np.isin(detections.class_id, ANIMAL_CLASS_IDS)
    animal_detections = detections[mask]
    
    if len(animal_detections) > 0:
        labels = [
            f"{CLASS_NAMES_DICT[class_id]} {confidence:0.2f}"
            for confidence, class_id 
            in zip(animal_detections.confidence, animal_detections.class_id)
        ]
        annotated_frame = box_annotator.annotate(scene=frame.copy(), detections=animal_detections)
        annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=animal_detections, labels=labels)
        return annotated_frame
    
    return frame

def generate_video_frames(video_path):
    """Generator function to process video and yield frames for streaming."""
    if not os.path.exists(video_path):
        print(f"Video path does not exist: {video_path}")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video file: {video_path}")
        return

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        
        annotated_frame = process_frame(frame)
        
        (flag, encodedImage) = cv2.imencode(".jpg", annotated_frame)
        if not flag:
            continue
        
        yield(b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + 
              bytearray(encodedImage) + b'\r\n')
    
    cap.release()

# --- Flask Routes ---
@app.route('/')
def index():
    """Renders the main page with a list of available videos."""
    video_files = [f for f in os.listdir(VIDEO_DIR) if f.endswith(('.mp4', '.mov', 'avi', 'mkv'))]
    return render_template('index.html', videos=video_files)

@app.route('/upload', methods=['POST'])
def upload_file():
    """Handles local video file uploads."""
    if 'file' not in request.files:
        return jsonify({"success": False, "error": "No file part"})
    file = request.files['file']
    if file.filename == '':
        return jsonify({"success": False, "error": "No selected file"})
    if file:
        filename = file.filename
        file.save(os.path.join(app.config['UPLOAD_FOLDER'], filename))
        return jsonify({"success": True, "filename": filename})
    return jsonify({"success": False, "error": "File upload failed"})

@app.route('/download', methods=['POST'])
def download_youtube_video():
    """Handles YouTube video downloads."""
    url = request.json.get('url')
    if not url:
        return jsonify({"success": False, "error": "No URL provided"})

    try:
        video_id = url.split("v=")[-1].split("&")[0].split("/")[-1]
        filename = f"{video_id}.mp4"
        save_path = os.path.join(VIDEO_DIR, filename)

        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=p4]/best',
            'outtmpl': save_path,
            'noplaylist': True,
        }
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.download([url])
        
        return jsonify({"success": True, "filename": filename})
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/video_feed/<filename>')
def video_feed(filename):
    """Route to stream processed video frames."""
    video_path = os.path.join(VIDEO_DIR, filename)
    return Response(generate_video_frames(video_path),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# --- Main Execution ---
if __name__ == '__main__':
    model_loader_thread = threading.Thread(target=load_model)
    model_loader_thread.start()
    model_loader_thread.join() 
    
    setup_model_constants()
    
    app.run(debug=True, port=5001)

