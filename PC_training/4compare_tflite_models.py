import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import matplotlib.pyplot as plt
import time
import os

DATASET_DIR = "dataset"
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# ----------------- Data generator (no aug, just preprocessing) -----------------
datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

val_gen = datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)



def evaluate_tflite(model_path):
    """Return (accuracy, avg_latency_seconds) for a TFLite model."""
    interpreter = tf.lite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    y_true = []
    y_pred = []

    start = time.time()
    for i in range(len(val_gen)):
        x_batch, y_batch = val_gen[i]
        for j in range(x_batch.shape[0]):
            img = x_batch[j:j + 1]
            img = img.astype(input_details[0]["dtype"])
            interpreter.set_tensor(input_details[0]["index"], img)
            interpreter.invoke()
            output = interpreter.get_tensor(output_details[0]["index"])
            prob = float(output[0][0])
            y_pred.append(1 if prob >= 0.5 else 0)
            y_true.append(int(y_batch[j]))
    end = time.time()

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = (y_true == y_pred).mean()
    latency = (end - start) / len(y_true)
    return acc, latency


models = {
    "FP32": "resistor_classifier_float32_tf211.tflite",
    "INT8 (DynamicRange)": "resistor_classifier_dr_tf211.tflite",
}

model_names = []
accuracies = []
latencies_ms = []

for name, path in models.items():
    if not os.path.exists(path):
        print(f"Missing model file: {path}, skipping")
        continue

    print(f"\nEvaluating {name} ({path})...")
    acc, lat = evaluate_tflite(path)
    acc_pct = acc * 100
    lat_ms = lat * 1000.0

    model_names.append(name)
    accuracies.append(acc_pct)
    latencies_ms.append(lat_ms)

    print(f"{name}: accuracy={acc_pct:.2f} %, avg latency={lat_ms:.2f} ms")

# ----------------- Pretty comparison plots -----------------
if len(model_names) == 0:
    print("No models evaluated – nothing to plot.")
else:
    x = np.arange(len(model_names))
    bar_width = 0.6

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    fig.suptitle("FP32 vs INT8 Resistor Classifier – Latency & Accuracy", fontsize=14)

    # ----- 1) Latency subplot -----
    ax_lat = axes[0]
    bars_lat = ax_lat.bar(x, latencies_ms, bar_width)

    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels(model_names, rotation=10)
    ax_lat.set_ylabel("Avg latency per image (ms)")
    ax_lat.set_title("Inference Latency")

    # If one model is much slower/faster, switch to log scale to avoid “blue wall”
    max_lat = max(latencies_ms)
    min_lat = min(latencies_ms)
    if max_lat / max(min_lat, 1e-6) > 10:  # >10× difference → log scale
        ax_lat.set_yscale("log")
        ax_lat.set_ylabel("Avg latency per image (ms, log-scale)")

    # Value labels on top of bars
    for b in bars_lat:
        h = b.get_height()
        ax_lat.text(
            b.get_x() + b.get_width() / 2,
            h * (1.05 if ax_lat.get_yscale() == "linear" else 1.1),
            f"{h:.1f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    # ----- 2) Accuracy subplot -----
    ax_acc = axes[1]
    bars_acc = ax_acc.bar(x, accuracies, bar_width)

    ax_acc.set_xticks(x)
    ax_acc.set_xticklabels(model_names, rotation=10)
    ax_acc.set_ylabel("Accuracy (%)")
    ax_acc.set_ylim(0, 100)
    ax_acc.set_title("Classification Accuracy")

    for b in bars_acc:
        h = b.get_height()
        ax_acc.text(
            b.get_x() + b.get_width() / 2,
            h + 1,
            f"{h:.1f}%",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig("fp32_vs_int8_latency_accuracy.png", dpi=200)
    plt.show()
    print("Saved comparison to fp32_vs_int8_latency_accuracy.png")

