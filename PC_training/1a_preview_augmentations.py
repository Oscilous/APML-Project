import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# -------------------------
# Paths & settings
# -------------------------
DATASET_DIR = "dataset"   # same folder you train on
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# -------------------------
# Augmentation generator
# -------------------------
aug_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    validation_split=0.2,
    rotation_range=10,
    width_shift_range=0.1,
    height_shift_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True
)

# We take from training subset to see augmented images
aug_gen = aug_datagen.flow_from_directory(
    DATASET_DIR,
    target_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    subset="training",
    shuffle=True
)

# -------------------------
# Fetch one batch
# -------------------------
images, labels = next(aug_gen)

# Preprocess_input makes images look weird (because it normalizes like ImageNet),
# so we undo the scaling for visualization.
def unprocess(img):
    img = img.copy()
    img = img + 1.0
    img = img * 127.5
    return np.clip(img, 0, 255).astype("uint8")

# -------------------------
# Plot a grid
# -------------------------
plt.figure(figsize=(12, 6))
for i in range(12):  # show 12 augmented images
    ax = plt.subplot(3, 4, i+1)
    ax.imshow(unprocess(images[i]))
    ax.set_title(f"Label: {int(labels[i])}")
    ax.axis("off")

plt.tight_layout()
plt.show()
