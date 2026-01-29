# Resistor Classifier - Edge ML Project

A binary image classifier that detects resistors using MobileNetV2, trained on PC and deployed on Raspberry Pi with TFLite.

## Project Structure

```
├── PC_training/          # Model training & conversion (run on PC)
│   ├── 1train_resistor_model.py      # Train MobileNetV2 classifier
│   ├── 2convert_to_tflite_quant.py   # Convert to float32 TFLite
│   ├── 3_convert_to_tflite_int8.py   # Convert to int8 quantized TFLite
│   ├── 4compare_tflite_models.py     # Benchmark TFLite models
│   └── dataset/                      # Training images (resistor/no_resistor)
│
├── Pi_Code/              # Raspberry Pi deployment
│   ├── 1_Dataset_Collection/         # Flask app for capturing dataset images
│   │   └── app.py
│   ├── 3_Inference_MobileNetV2/      # Live camera inference
│   │   ├── live_resistor_cam_v2.py   # Float32 model inference
│   │   └── live_resistor_cam_v2_quantized.py  # Quantized model inference
│   └── dataset/                      # Pi-collected images
```

## Requirements

- **PC**: Python 3.x, TensorFlow 2.11, OpenCV, Matplotlib
- **Pi**: Python 3.13, tflite-runtime 2.11, OpenCV, Picamera2

## How to Run

### 1. Train Model (PC)

```bash
cd PC_training
pip install -r requirements.txt
python 1train_resistor_model.py
python 2convert_to_tflite_quant.py
python 3_convert_to_tflite_int8.py
```

### 2. Collect Dataset (Raspberry Pi)

```bash
cd Pi_Code/1_Dataset_Collection
python app.py
# Open browser at http://<pi-ip>:5000
```

### 3. Run Inference (Raspberry Pi)

```bash
cd Pi_Code/3_Inference_MobileNetV2
source .venv313/bin/activate
python live_resistor_cam_v2.py
```

Press `q` to quit the live camera window.

## Model Outputs

| File | Type | Size |
|------|------|------|
| `resistor_classifier_mnv2_tf211.h5` | Keras | Full model |
| `resistor_classifier_float32_tf211.tflite` | TFLite | Float32 |
| `resistor_classifier_int8.tflite` | TFLite | Int8 quantized |
