import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
from picamera2 import Picamera2
import atexit
import time
import os

os.environ.setdefault("DISPLAY", ":0")
os.environ.setdefault("XAUTHORITY", os.path.expanduser("~/.Xauthority"))
os.environ["QT_QPA_PLATFORM"] = "xcb"

try:
    from libcamera import controls
except Exception:
    controls = None

MODEL_PATH = "resistor_classifier_int8_tf211.tflite"
IMG_SIZE = (224, 224)
PREPROCESS_MODE = "mobilenet"
WINDOW_NAME = "Resistor Classifier (press q to quit)"

interpreter = tflite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

input_index = input_details[0]["index"]
output_index = output_details[0]["index"]
input_dtype = input_details[0]["dtype"]
output_dtype = output_details[0]["dtype"]

in_scale, in_zero = input_details[0].get("quantization", (0.0, 0))
is_input_quantized = in_scale not in (0.0, None)
out_scale, out_zero = output_details[0].get("quantization", (0.0, 0))
is_output_quantized = out_scale not in (0.0, None)

cam = Picamera2()
preview_cfg = cam.create_preview_configuration(
    main={"size": (640, 480), "format": "BGR888"}
)
cam.configure(preview_cfg)
cam.start()

if controls is not None:
    try:
        cam.set_controls({
            "FrameRate": 10.0,
            "AwbEnable": True,
            "AeEnable": True,
            "AfMode": controls.AfModeEnum.Continuous,
            "AfSpeed": controls.AfSpeedEnum.Normal,
        })
        print("Autofocus enabled.")
    except Exception as e:
        print("Autofocus error:", e)


def cleanup():
    try:
        cam.stop()
    except Exception:
        pass
    cv2.destroyAllWindows()


atexit.register(cleanup)


def preprocess_roi(bgr):
    img_resized = cv2.resize(bgr, IMG_SIZE)
    img = img_resized.astype(np.float32)

    if PREPROCESS_MODE == "mobilenet":
        img = (img / 127.5) - 1.0
    else:
        img = img / 255.0

    img = np.expand_dims(img, 0)

    if is_input_quantized and input_dtype in (np.uint8, np.int8):
        if in_scale == 0.0:
            if input_dtype == np.uint8:
                q = np.clip((img + 1.0) * 127.5, 0, 255).astype(np.uint8)
            else:
                q = np.clip(img * 127.0, -128, 127).astype(np.int8)
        else:
            q = np.round(img / in_scale + in_zero).astype(input_dtype)
        return q

    return img.astype(input_dtype)


def infer_score(frame_bgr):
    img = preprocess_roi(frame_bgr)

    t0 = time.perf_counter()
    interpreter.set_tensor(input_index, img)
    interpreter.invoke()
    output = interpreter.get_tensor(output_index)[0]
    t1 = time.perf_counter()

    inf_ms = (t1 - t0) * 1000.0

    if is_output_quantized and output_dtype in (np.uint8, np.int8):
        score = (float(output[0]) - out_zero) * out_scale
    else:
        score = float(output[0])

    label = "RESISTOR" if score > 0.5 else "NO RESISTOR"
    return score, label, inf_ms


def main_loop():
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    ema_ms = None
    alpha = 0.12

    if is_input_quantized and input_dtype == np.int8:
        model_type_str = "INT8"
    elif is_input_quantized:
        model_type_str = "Quantized (uint8)"
    else:
        model_type_str = f"Float ({input_dtype})"

    while True:
        frame_rgb = cam.capture_array()
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        score, label, inf_ms = infer_score(frame_bgr)

        if ema_ms is None:
            ema_ms = inf_ms
        else:
            ema_ms = alpha * inf_ms + (1 - alpha) * ema_ms

        inf_fps = 1000.0 / ema_ms if ema_ms > 0 else 0.0

        color = (0, 255, 0) if label == "RESISTOR" else (0, 0, 255)

        overlay_texts = [
            f"Type: {model_type_str}",
            f"Inf: {inf_ms:.1f} ms (avg {ema_ms:.1f} ms)",
            f"FPS: {inf_fps:.1f}",
            f"Confidence: {score:.2f}",
        ]

        pad = 6
        line_h = 22
        rect_w = 280
        rect_h = line_h * len(overlay_texts) + pad * 2

        cv2.rectangle(frame_bgr, (10, 10), (10 + rect_w, 10 + rect_h), (0, 0, 0), -1)

        for i, ln in enumerate(overlay_texts):
            y = 10 + pad + (i + 1) * line_h - 6
            cv2.putText(frame_bgr, ln, (16, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 1, cv2.LINE_AA)

        # Add full-frame border
        border_color = (0, 255, 0) if label == "RESISTOR" else (0, 0, 255)
        th = 6
        h, w, _ = frame_bgr.shape
        cv2.rectangle(frame_bgr, (0, 0), (w - 1, h - 1), border_color, th)

        cv2.imshow(WINDOW_NAME, frame_bgr)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == 27:
            break


if __name__ == "__main__":
    print("Starting live inference. Press 'q'.")
    time.sleep(1.0)
    main_loop()
