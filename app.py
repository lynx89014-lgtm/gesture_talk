import json
import math
import os
import threading
import urllib.error
import urllib.request
from collections import OrderedDict, deque

import cv2
import numpy as np
import mediapipe as mp
from numpy_lstm import NumpyLSTMModel
from flask import Flask, render_template, jsonify, request, Response
from flask_cors import CORS
from deep_translator import GoogleTranslator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Static assets live in public/static so Vercel serves them from its CDN.
# Flask serves the same folder at /static when running locally.
app = Flask(
    __name__,
    static_folder=os.path.join(BASE_DIR, "public", "static"),
    static_url_path="/static",
)
CORS(app)

# =========================
# SUPPORTED LANGUAGES
# =========================
# Display name -> language code used by Google Translate.

LANG_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Marathi": "mr",
    "Bengali": "bn",
    "Tamil": "ta",
    "Malayalam": "ml",
    "Gujarati": "gu",
    "Urdu": "ur",
    "Punjabi": "pa",
    "Nepali": "ne",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Arabic": "ar",
    "Chinese": "zh-CN",
    "Japanese": "ja",
    "Korean": "ko",
    "Thai": "th",
    "Russian": "ru",
    "Portuguese": "pt",
}

# The list of names shown in the dropdown on the page
LANGUAGES = list(LANG_CODES.keys())

# =========================
# LOAD MODEL
# =========================

# Weights exported from isl_lstm_model.keras (see export_weights.py); numpy-only
# inference keeps the serverless bundle under Vercel's 500 MB limit.
model = NumpyLSTMModel(os.path.join(BASE_DIR, "isl_lstm_weights.npz"))
labels = np.load(os.path.join(BASE_DIR, "labels.npy"))
LABEL_SET = set(str(l) for l in labels)
NUM_CLASSES = len(labels)

# Keras predict is not guaranteed thread-safe; Vercel Fluid compute can run
# concurrent requests on one instance.
model_lock = threading.Lock()

# =========================
# SETTINGS
# =========================

HOLD_FRAMES = 3
CONF_THRESHOLD = 0.40

SEQUENCE_LENGTH = 20
PREDICTION_HISTORY_LEN = 4
PREDICTION_QUEUE_LEN = 4
LANDMARK_SIZE = 126

# The original local loop read ~30 fps from the webcam and appended every 2nd
# frame to the sequence (frame_counter % 2 == 0). The browser now does that
# sampling and sends ~15 frames per second, so every frame received here is
# one sequence sample.
MAX_FRAMES_PER_REQUEST = 8
MAX_FRAME_BYTES = 1_000_000

# =========================
# MEDIAPIPE
# =========================

mp_hands = mp.solutions.hands


def create_hands():
    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=0,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6
    )


# One Hands tracker per browser session (per instance), so MediaPipe's
# frame-to-frame tracking behaves like the original single-user loop and
# trackers are never shared between concurrent users.
MAX_HANDS_SESSIONS = 16
hands_sessions = OrderedDict()
hands_sessions_lock = threading.Lock()


def get_hands(session_id):
    with hands_sessions_lock:
        entry = hands_sessions.get(session_id)
        if entry is not None:
            hands_sessions.move_to_end(session_id)
            return entry
        if len(hands_sessions) >= MAX_HANDS_SESSIONS:
            hands_sessions.popitem(last=False)
        entry = (create_hands(), threading.Lock())
        hands_sessions[session_id] = entry
        return entry

# =========================
# LANDMARK EXTRACTION
# =========================

def extract_landmarks(results):

    left = [0]*63
    right = [0]*63

    if results.multi_hand_landmarks and results.multi_handedness:

        for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):

            hand_label = results.multi_handedness[idx].classification[0].label

            coords = []
            for lm in hand_landmarks.landmark:
                coords.extend([lm.x, lm.y, lm.z])

            if hand_label == "Left":
                left = coords
            else:
                right = coords

    points = np.array(left + right).reshape(42,3)

    base = points[0]
    points = points - base

    scale = np.linalg.norm(points[12][:2])
    if scale == 0:
        scale = 1

    points = points / scale

    return points.reshape(-1)

# =========================
# RECOGNITION STATE
# =========================
# Serverless instances don't share memory, so the recognition state that used
# to live in globals is round-tripped through the browser on every request.


class InvalidState(ValueError):
    pass


def _finite_vector(values, size):
    if not isinstance(values, list) or len(values) != size:
        raise InvalidState("bad vector size")
    for v in values:
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v):
            raise InvalidState("bad vector value")
    return values


def load_state(raw):
    data = raw if isinstance(raw, dict) else {}

    seq = data.get("sequence") or []
    hist = data.get("prediction_history") or []
    queue = data.get("prediction_queue") or []
    if not isinstance(seq, list) or not isinstance(hist, list) or not isinstance(queue, list):
        raise InvalidState("bad state containers")

    sequence = deque(
        (np.array(_finite_vector(v, LANDMARK_SIZE), dtype=np.float64) for v in seq[-SEQUENCE_LENGTH:]),
        maxlen=SEQUENCE_LENGTH,
    )
    prediction_history = deque(
        (np.array(_finite_vector(v, NUM_CLASSES), dtype=np.float32) for v in hist[-PREDICTION_HISTORY_LEN:]),
        maxlen=PREDICTION_HISTORY_LEN,
    )
    for l in queue:
        if l not in LABEL_SET:
            raise InvalidState("bad label")
    prediction_queue = deque((np.str_(l) for l in queue[-PREDICTION_QUEUE_LEN:]), maxlen=PREDICTION_QUEUE_LEN)

    current_sign = data.get("current_sign")
    pending_word = data.get("pending_word")
    if current_sign is not None and current_sign not in LABEL_SET:
        raise InvalidState("bad current_sign")
    if pending_word is not None and pending_word not in LABEL_SET:
        raise InvalidState("bad pending_word")

    hold_counter = data.get("hold_counter", 0)
    confidence = data.get("confidence", 0)
    if not isinstance(hold_counter, int) or isinstance(hold_counter, bool) or not (0 <= hold_counter <= 10_000):
        raise InvalidState("bad hold_counter")
    if not isinstance(confidence, (int, float)) or not math.isfinite(confidence):
        raise InvalidState("bad confidence")

    return {
        "sequence": sequence,
        "prediction_history": prediction_history,
        "prediction_queue": prediction_queue,
        "current_sign": current_sign,
        "confidence": confidence,
        "pending_word": pending_word,
        "hold_counter": hold_counter,
    }


def dump_state(state):
    return {
        "sequence": [v.tolist() for v in state["sequence"]],
        "prediction_history": [v.tolist() for v in state["prediction_history"]],
        "prediction_queue": [str(l) for l in state["prediction_queue"]],
        "current_sign": None if state["current_sign"] is None else str(state["current_sign"]),
        "confidence": float(state["confidence"]),
        "pending_word": None if state["pending_word"] is None else str(state["pending_word"]),
        "hold_counter": int(state["hold_counter"]),
    }

# =========================
# FRAME PROCESSING
# =========================
# Same pipeline as the original generate_frames() loop, applied to frames the
# browser captured instead of a server-side webcam.

def process_frame(frame, hands, state):

    sequence = state["sequence"]
    prediction_history = state["prediction_history"]
    prediction_queue = state["prediction_queue"]

    frame = cv2.flip(frame,1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    landmarks = extract_landmarks(results)

    sequence.append(landmarks)

    if len(sequence) == SEQUENCE_LENGTH:

        input_data = np.expand_dims(sequence, axis=0)

        with model_lock:
            prediction = model.predict(input_data, verbose=0)[0]

        prediction_history.append(prediction)

        avg_pred = np.mean(prediction_history, axis=0)

        idx = np.argmax(avg_pred)
        conf = avg_pred[idx]
        label = labels[idx]

        prediction_queue.append(label)

        if len(prediction_queue) == prediction_queue.maxlen:
            label = max(set(prediction_queue), key=prediction_queue.count)

        if conf > CONF_THRESHOLD and label != "NO_SIGN":

            state["current_sign"] = label
            state["confidence"] = round(conf*100,2)

            state["hold_counter"] += 1

            if state["hold_counter"] >= HOLD_FRAMES:
                state["pending_word"] = label

        else:

            state["hold_counter"] = max(0,state["hold_counter"]-1)

            if state["hold_counter"] == 0:
                state["current_sign"] = None
                state["confidence"] = 0

# =========================
# ROUTES
# =========================

@app.route("/api/process_frames", methods=["POST"])
def process_frames():

    frames = request.files.getlist("frames")
    if not frames or len(frames) > MAX_FRAMES_PER_REQUEST:
        return jsonify({"error": "Send between 1 and 8 frames."}), 400

    session_id = request.form.get("session_id", "")
    if not (8 <= len(session_id) <= 64) or not session_id.replace("-", "").isalnum():
        return jsonify({"error": "Invalid session."}), 400

    try:
        state = load_state(json.loads(request.form.get("state") or "{}"))
    except (InvalidState, json.JSONDecodeError):
        return jsonify({"error": "Invalid recognition state."}), 400

    hands, hands_lock = get_hands(session_id)

    with hands_lock:
        for f in frames:
            data = f.read(MAX_FRAME_BYTES + 1)
            if not data or len(data) > MAX_FRAME_BYTES:
                return jsonify({"error": "Frame too large."}), 400
            frame = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({"error": "Could not decode frame."}), 400
            process_frame(frame, hands, state)

    return jsonify({
        "state": dump_state(state),
        "hold_progress": min(100, round(state["hold_counter"] / HOLD_FRAMES * 100)),
    })

# =========================
# TRANSLATE
# =========================

@app.route("/api/translate", methods=["POST"])
def translate():

    sentence = request.json.get("sentence")
    language = request.json.get("language")

    if sentence:
        sentence = sentence.replace("_"," ")

    # Convert the dropdown name (e.g. "Hindi") into its code (e.g. "hi").
    # If something unexpected comes in, fall back to using it as-is.
    target_code = LANG_CODES.get(language, language)

    if not sentence:
        return jsonify({"error": "No sentence provided"}), 400

    try:
        translated = GoogleTranslator(source="auto", target=target_code).translate(sentence)
    except Exception as exc:
        return jsonify({"error": f"Translation service unavailable: {exc}"}), 502

    return jsonify({"translated":translated})

# =========================
# SPEAK
# =========================

CHARIOT_TTS_URL = "https://api.chariot.in/v1/tts"
CHARIOT_VOICE_ID = os.environ.get(
    "CHARIOT_VOICE_ID", "75964add-fff7-47a1-a8b9-d54ad49c2de0"
)
MAX_SPEECH_TEXT_LENGTH = 4000


@app.route("/api/speak", methods=["POST"])
def speak():
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return jsonify({"error": "A JSON request is required."}), 400

    text = payload.get("text")
    if not isinstance(text, str):
        return jsonify({"error": "Speech text must be a string."}), 400
    text = text.strip()
    if not text:
        return jsonify({"error": "Speech text cannot be empty."}), 400
    if len(text) > MAX_SPEECH_TEXT_LENGTH:
        return jsonify({"error": "Speech text is too long."}), 400

    api_key = os.environ.get("CHARIOT_API_KEY")
    if not api_key:
        return jsonify({"error": "Speech service is not configured."}), 503

    body = json.dumps({
        "voice_id": CHARIOT_VOICE_ID,
        "text": text,
        "model_type": "chariot-multilingual-v1",
    }).encode("utf-8")
    upstream_request = urllib.request.Request(
        CHARIOT_TTS_URL,
        data=body,
        headers={
            "chariotai-api-key": api_key,
            "Content-Type": "application/json",
            "Accept": "audio/wav",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(upstream_request, timeout=25) as upstream:
            audio = upstream.read(12_000_000 + 1)
            if len(audio) > 12_000_000:
                return jsonify({"error": "Generated audio exceeded the size limit."}), 502
            if not audio:
                return jsonify({"error": "Speech service returned empty audio."}), 502
            return Response(audio, mimetype="audio/wav", headers={"Cache-Control": "no-store"})
    except urllib.error.HTTPError as exc:
        exc.close()
        return jsonify({"error": "Speech generation failed."}), 502
    except (urllib.error.URLError, TimeoutError, OSError):
        return jsonify({"error": "Speech service is temporarily unavailable."}), 502

# =========================

@app.route("/")
def landing():
    return render_template("landing.html")

@app.route("/app")
def index():
    return render_template("index.html", languages=LANGUAGES)


@app.after_request
def add_security_headers(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["Permissions-Policy"] = "camera=(self), microphone=(), geolocation=()"
    return response

# =========================

if __name__ == "__main__":
    app.run(debug=True)
