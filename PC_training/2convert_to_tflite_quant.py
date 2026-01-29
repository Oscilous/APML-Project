import tensorflow as tf

KERAS_MODEL_PATH = "resistor_classifier_mnv2_tf211.h5"

# Float32 baseline TFLite
TFLITE_FP32 = "resistor_classifier_float32_tf211.tflite"

# Dynamic-range quantized TFLite
TFLITE_DR = "resistor_classifier_dr_tf211.tflite"

# -------------------------
# Load model
# -------------------------
model = tf.keras.models.load_model(KERAS_MODEL_PATH)
print("Loaded model from:", KERAS_MODEL_PATH)

# -------------------------
# 1) Plain FP32 TFLite
# -------------------------
converter_fp32 = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model_fp32 = converter_fp32.convert()

with open(TFLITE_FP32, "wb") as f:
    f.write(tflite_model_fp32)

print("Saved FP32 TFLite model to:", TFLITE_FP32)

# -------------------------
# 2) Dynamic-range quantized TFLite
# -------------------------
converter_dr = tf.lite.TFLiteConverter.from_keras_model(model)
converter_dr.optimizations = [tf.lite.Optimize.DEFAULT]  # dynamic range

tflite_model_dr = converter_dr.convert()

with open(TFLITE_DR, "wb") as f:
    f.write(tflite_model_dr)

print("Saved dynamic-range TFLite model to:", TFLITE_DR)
