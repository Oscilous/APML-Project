import os
import time
import cv2
import numpy as np
import tflite_runtime.interpreter as tflite
import matplotlib.pyplot as plt

DATASET_DIR = "dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16   # unused now, but kept for structure

# -------------------------------------------------------------------
# Manual MobileNetV2 preprocessing:  img -> float32 -> [-1, 1]
# -------------------------------------------------------------------
def preprocess_mobilenet_v2(img):
    img = cv2.resize(img, IMAGE_SIZE)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32)
    img = img / 127.5 - 1.0
    return img


# -------------------------------------------------------------------
# Load dataset manually instead of ImageDataGenerator
# -------------------------------------------------------------------
def load_dataset(path):
    images = []
    labels = []

    classes = sorted(os.listdir(path))
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    for cls in classes:
        cls_path = os.path.join(path, cls)
        if not os.path.isdir(cls_path):
            continue

        for fname in os.listdir(cls_path):
            p = os.path.join(cls_path, fname)
            if not (fname.lower().endswith(".jpg") or fname.lower().endswith(".png")):
                continue

            img = cv2.imread(p)
            if img is None:
                continue

            img = preprocess_mobilenet_v2(img)
            images.append(img)
            labels.append(class_to_idx[cls])

    return np.array(images), np.array(labels)


print("Loading dataset manually...")
X, y = load_dataset(DATASET_DIR)
print(f"Loaded {len(X)} images.")


# -------------------------------------------------------------------
# TFLite evaluation
# -------------------------------------------------------------------
def evaluate_tflite(model_path):
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()

    input_info = interpreter.get_input_details()[0]
    output_info = interpreter.get_output_details()[0]

    input_idx = input_info["index"]
    output_idx = output_info["index"]

    input_dtype = input_info["dtype"]
    input_scale, input_zero = input_info["quantization"]

    predictions = []

    start = time.time()
    for i in range(len(X)):
        sample = X[i:i+1]

        # ---------------------------------------------------------
        # FP32 model → feed float32
        # INT8 model → quantize using scale & zero-point
        # ---------------------------------------------------------
        if input_dtype == np.float32:
            inp = sample.astype(np.float32)

        elif input_dtype == np.int8:
            # sample is [-1, 1] float32 from preprocess()
            inp = sample / input_scale + input_zero
            inp = np.clip(np.round(inp), -128, 127).astype(np.int8)

        else:
            raise ValueError(f"Unsupported input dtype: {input_dtype}")

        interpreter.set_tensor(input_idx, inp)
        interpreter.invoke()

        out = interpreter.get_tensor(output_idx)
        prob = float(out[0][0])

        predictions.append(1 if prob >= 0.5 else 0)

    end = time.time()

    predictions = np.array(predictions)
    accuracy = (predictions == y).mean()
    latency = (end - start) / len(X)

    return accuracy, latency



models = {
    "FP32": "3_Inference_MobileNetV2/resistor_classifier_float32_tf211.tflite",
    "INT8": "3_Inference_MobileNetV2/resistor_classifier_int8_tf211.tflite",
}

names, accs, lats = [], [], []

for name, path in models.items():
    if not os.path.exists(path):
        print(f"Missing file: {path}")
        continue

    print(f"Evaluating {name}...")
    acc, lat = evaluate_tflite(path)

    names.append(name)
    accs.append(acc * 100)
    lats.append(lat * 1000)

    print(f"{name}: {acc*100:.2f}% accuracy, {lat*1000:.2f} ms")


# -------------------------------------------------------------------
# Plot
# -------------------------------------------------------------------
x = np.arange(len(names))
bw = 0.6
fig, ax = plt.subplots(1, 2, figsize=(11,4))
fig.suptitle("FP32 vs INT8 – Accuracy & Latency", fontsize=14)

# Latency
ax0 = ax[0]
bars = ax0.bar(x, lats, bw)
ax0.set_xticks(x)
ax0.set_xticklabels(names)
ax0.set_ylabel("Latency (ms)")
ax0.set_title("Inference Latency")

for b in bars:
    ax0.text(b.get_x()+b.get_width()/2, b.get_height()*1.05,
             f"{b.get_height():.1f}", ha="center")

# Accuracy
ax1 = ax[1]
bars2 = ax1.bar(x, accs, bw)
ax1.set_xticks(x)
ax1.set_xticklabels(names)
ax1.set_ylim(0,100)
ax1.set_ylabel("Accuracy (%)")
ax1.set_title("Classification Accuracy")

for b in bars2:
    ax1.text(b.get_x()+b.get_width()/2, b.get_height()+1,
             f"{b.get_height():.1f}%", ha="center")

plt.tight_layout(rect=[0,0,1,0.95])
plt.savefig("fp32_vs_int8_latency_accuracy.png", dpi=200)
plt.show()
