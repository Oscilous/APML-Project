import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -------------------------------
# Paths
# -------------------------------
KERAS_MODEL_PATH = "resistor_classifier_mnv2_tf211.h5"
TFLITE_INT8_PATH = "resistor_classifier_int8_tf211.tflite"
DATASET_DIR = "dataset"   # folder with resistor/no_resistor
IMG_SIZE = (224, 224)


# -------------------------------
# Representative dataset generator
# -------------------------------
def representative_data_gen():
    """
    Yield a small subset of real training images for INT8 calibration.
    Uses the SAME preprocessing as training (MobileNetV2).
    """
    datagen = ImageDataGenerator()  # no aug, just loading

    gen = datagen.flow_from_directory(
        DATASET_DIR,
        target_size=IMG_SIZE,
        batch_size=1,
        class_mode=None,
        shuffle=True,
    )

    # 200 samples for calibration 
    for _ in range(200):
        batch = next(gen)           # shape: (1, 224, 224, 3), float32 in [0,255]
        img = batch[0]              # shape: (224, 224, 3)
        img = preprocess_input(img) # MobileNetV2 [-1, 1]
        img = np.expand_dims(img, axis=0).astype(np.float32)
        yield [img]


# -------------------------------
# Convert to INT8 TFLite
# -------------------------------
print("Loading Keras model from:", KERAS_MODEL_PATH)
model = tf.keras.models.load_model(KERAS_MODEL_PATH)

converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Enable full integer quantization
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data_gen

# All ops INT8 if possible
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]

# Force input & output to int8
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8

print("Converting to INT8...")
tflite_int8_model = converter.convert()

with open(TFLITE_INT8_PATH, "wb") as f:
    f.write(tflite_int8_model)

print("Saved INT8 TFLite model to:", TFLITE_INT8_PATH)

