
"""
app.py — Main Flask application
================================
Serves the live emotion detection dashboard.
Endpoints:
  GET  /                    → dashboard UI
  GET  /video_feed          → MJPEG webcam stream with face detection
  POST /predict_audio       → record mic + predict audio emotion
  POST /detect_frame        → predict from uploaded image frame
  GET  /blockchain/records  → latest blockchain log entries
  GET  /blockchain/stats    → total count + emotion distribution
"""

import os, sys, base64, time, threading
import numpy as np
import cv2
from flask import Flask, Response, render_template, jsonify, request
from flask_cors import CORS

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import FLASK_HOST, FLASK_PORT, FLASK_DEBUG, EMOTIONS

app = Flask(__name__)
CORS(app)

# ── Lazy-load models (loaded once on first request) ────────────────────────

_image_model  = None
_audio_model  = None
_model_lock   = threading.Lock()

def get_models():
    global _image_model, _audio_model
    with _model_lock:
        if _image_model is None:
            try:
                from models.image_model import load_image_model
                _image_model = load_image_model()
                print("[APP] Image model loaded.")
            except FileNotFoundError as e:
                print(f"[APP WARN] {e}")
        if _audio_model is None:
            try:
                from models.audio_model import load_audio_model
                _audio_model = load_audio_model()
                print("[APP] Audio model loaded.")
            except FileNotFoundError as e:
                print(f"[APP WARN] {e}")
    return _image_model, _audio_model


# ── Webcam stream ──────────────────────────────────────────────────────────

camera    = None
cam_lock  = threading.Lock()
last_result = {"emotion": "—", "confidence": 0, "scores": {}}

def get_camera():
    global camera
    with cam_lock:
        if camera is None:
            camera = cv2.VideoCapture(0)
    return camera


def gen_frames():
    """Generator for MJPEG stream with overlaid emotion label."""
    from models.image_model import predict_image_emotion
    img_model, _ = get_models()
    cap = get_camera()

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Run prediction on every frame
        if img_model is not None:
            emotion, conf_dict, rect = predict_image_emotion(img_model, frame)
            if emotion and rect:
                x, y, w, h = rect
                # Draw face box
                cv2.rectangle(frame, (x, y), (x+w, y+h), (99, 202, 183), 2)
                label = f"{emotion.upper()}  {conf_dict[emotion]:.0f}%"
                cv2.putText(frame, label, (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (99, 202, 183), 2)
                last_result.update({"emotion": emotion,
                                    "confidence": conf_dict[emotion],
                                    "scores": conf_dict})

        _, buffer = cv2.imencode(".jpg", frame)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
               + frame_bytes + b"\r\n")


# ── Routes ─────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", emotions=EMOTIONS)


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/current_result")
def current_result():
    return jsonify(last_result)


@app.route("/predict_audio", methods=["POST"])
def predict_audio():
    """Record from mic, predict emotion, log to blockchain."""
    from models.audio_model  import record_audio, predict_audio_emotion
    from utils.fusion        import fuse_predictions, single_modality_result
    from blockchain.blockchain_interface import log_emotion

    _, aud_model = get_models()
    if aud_model is None:
        return jsonify({"error": "Audio model not loaded"}), 503

    try:
        audio_arr, sr = record_audio()
        aud_label, aud_conf = predict_audio_emotion(aud_model, audio_array=audio_arr)

        # Fuse with last image result if available
        if last_result["emotion"] != "—" and last_result["scores"]:
            result = fuse_predictions(last_result["scores"], aud_conf)
        else:
            result = single_modality_result(aud_conf, "audio")

        # Log to blockchain
        bc = log_emotion(
            emotion=result["emotion"],
            image_conf=last_result["confidence"],
            audio_conf=aud_conf.get(aud_label, 0),
            fused_conf=result["confidence"],
            input_type=result["input_type"],
        )

        return jsonify({
            "audio_emotion":     aud_label,
            "audio_confidence":  aud_conf,
            "fused_emotion":     result["emotion"],
            "fused_confidence":  result["confidence"],
            "all_scores":        result["all_scores"],
            "blockchain":        bc,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/log_current_frame", methods=["POST"])
def log_current_frame():
    """Log the current image detection result to blockchain (image-only)."""
    from blockchain.blockchain_interface import log_emotion

    if last_result["emotion"] == "—":
        return jsonify({"error": "No face detected yet"}), 400

    bc = log_emotion(
        emotion=last_result["emotion"],
        image_conf=last_result["confidence"],
        audio_conf=0,
        fused_conf=last_result["confidence"],
        input_type="image_only",
    )
    return jsonify({"blockchain": bc, "emotion": last_result["emotion"]})


@app.route("/blockchain/records")
def blockchain_records():
    from blockchain.blockchain_interface import get_latest_records
    count = int(request.args.get("count", 15))
    records = get_latest_records(count)
    return jsonify(records)


@app.route("/blockchain/stats")
def blockchain_stats():
    from blockchain.blockchain_interface import get_total_records, get_latest_records
    total = get_total_records()
    records = get_latest_records(100)
    dist = {e: 0 for e in EMOTIONS}
    for r in records:
        if r["emotion"] in dist:
            dist[r["emotion"]] += 1
    return jsonify({"total": total, "distribution": dist})


# ── Entry point ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  Emotion Detection System — Starting...")
    print(f"  Open browser:  http://localhost:{FLASK_PORT}")
    print("=" * 55 + "\n")
    get_models()   # pre-load models on startup
    app.run(host=FLASK_HOST, port=FLASK_PORT, debug=FLASK_DEBUG,
            use_reloader=False)