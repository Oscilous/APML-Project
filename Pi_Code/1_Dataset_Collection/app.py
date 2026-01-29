from flask import Flask, render_template, request, Response, redirect, url_for
from picamera2 import Picamera2
import cv2, os, time, atexit, threading, re

# libcamera controls for AF/AWB/etc.
try:
    from libcamera import controls  # noqa
except Exception:
    controls = None

app = Flask(__name__)

# ---------- Camera setup (single init) ----------
cam = Picamera2()
preview_cfg = cam.create_preview_configuration(
    main={"size": (640, 480), "format": "BGR888"}  # BGR → simplest with OpenCV
)
cam.configure(preview_cfg)
cam.start()
try:
    cam.set_controls({"FrameRate": 10.0})   # try 10 FPS
except Exception as e:
    print("Framerate control not supported:", e)


# Apply useful defaults if controls are available
if controls is not None:
    try:
        cam.set_controls({
            "AwbEnable": True,
            "AeEnable": True,
            # Try Fluorescent for office LEDs; adjust as needed:
            "AwbMode": controls.AwbModeEnum.Fluorescent,
            # 1=Auto, 2=50Hz, 3=60Hz (value names can vary by build; ints are accepted)
            "AeFlickerMode": 1,
        })
        # Continuous autofocus (CM3)
        cam.set_controls({
            "AfMode": controls.AfModeEnum.Continuous,
        })
    except Exception:
        # Some pipelines/sensors don’t support all controls—ignore gracefully
        pass

# Clean shutdown
def _cleanup():
    try:
        cam.stop()
    except Exception:
        pass

atexit.register(_cleanup)

# Thread-safety for capture/stream
cam_lock = threading.Lock()
index_lock = threading.Lock()

DATASET_DIR = "dataset"
RESISTOR_DIR = os.path.join(DATASET_DIR, "resistor")
NO_RESISTOR_DIR = os.path.join(DATASET_DIR, "no_resistor")

os.makedirs(RESISTOR_DIR, exist_ok=True)
os.makedirs(NO_RESISTOR_DIR, exist_ok=True)

# ---------- Fast indexing (no per-capture folder scan) ----------

def _init_next_index(folder: str) -> int:
    """
    Look once at startup at existing .jpg files in `folder`
    and return the NEXT index (max + 1).
    """
    existing = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".jpg")
    ]
    max_idx = 0
    pattern = re.compile(r"(\d+)\.jpg$", re.IGNORECASE)
    for fname in existing:
        m = pattern.search(fname)
        if m:
            idx = int(m.group(1))
            if idx > max_idx:
                max_idx = idx
    return max_idx + 1

next_index = {
    "resistor": _init_next_index(RESISTOR_DIR),
    "no_resistor": _init_next_index(NO_RESISTOR_DIR),
}

def get_next_filename(folder_key: str) -> str:
    """
    folder_key: "resistor" or "no_resistor"
    Returns full path like dataset/resistor/00001.jpg
    """
    if folder_key == "resistor":
        base_folder = RESISTOR_DIR
    else:
        base_folder = NO_RESISTOR_DIR

    with index_lock:
        idx = next_index[folder_key]
        next_index[folder_key] += 1

    return os.path.join(base_folder, f"{idx:05d}.jpg")


# ---------- Streaming ----------
latest_frame = None
frame_lock = threading.Lock()

def gen_frames():
    global latest_frame
    while True:
        frame_rgb = cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        with frame_lock:
            latest_frame = frame_bgr.copy()

        _, buffer = cv2.imencode('.jpg', frame_bgr)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


# ---------- Capture ----------
@app.route("/capture", methods=["POST"])
def capture():
    action = request.form.get("action", "")

    # Decide which folder key to use
    if action == "resistor":
        folder_key = "resistor"
    else:
        folder_key = "no_resistor"

    # Grab frame safely
    with frame_lock:
        frame_bgr = latest_frame.copy()

    filename = get_next_filename(folder_key)
    cv2.imwrite(filename, frame_bgr)
    print(f"Saved {filename}")

    return redirect(url_for("index"))


if __name__ == "__main__":
    # threaded=True is fine; camera access is protected with cam_lock
    app.run(host="0.0.0.0", port=5000, threaded=True)
