# 🔴 Snapdragon NPU Studio

### Intelligence at the Edge.

A local AI laboratory exploring AI acceleration on Qualcomm Snapdragon processors using the Qualcomm Neural Processing Unit (NPU).

Snapdragon NPU Studio brings computer vision, image classification, YOLO object detection, and hardware performance benchmarking together in one interactive web application.

## 🚀 Project Overview

The project aims to demonstrate how AI models can run locally using Qualcomm's NPU and ONNX Runtime QNN Execution Provider.

### Main Features

- **Image Classification:** Classify images using MobileNetV2.
- **YOLO Object Detection:** Detect objects and visualize bounding boxes.
- **Live Webcam:** Real-time camera-based object detection.
- **NPU Acceleration:** Explore inference using Qualcomm QNN.
- **CPU vs NPU Benchmarking:** Compare inference performance.
- **Interactive Dashboard:** Monitor model status and available hardware information.
- **Liquid Glass UI:** A modern Snapdragon-inspired interface.

## 🧠 Technology Stack

| Area         | Technologies                    |
| ------------ | ------------------------------- |
| Frontend     | React, Vite, CSS                |
| Backend      | Python, FastAPI                 |
| AI Models    | MobileNetV2, YOLO11             |
| Model Format | ONNX                            |
| Inference    | ONNX Runtime                    |
| Acceleration | Qualcomm QNN Execution Provider |
| Hardware     | Qualcomm Snapdragon NPU         |

## 🏗️ Project Architecture

```text
Snapdragon-NPU-Studio/
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── backend/
│   ├── npu_inference.py
│   ├── npu_web_app.py
│   └── ...
│
├── models/
│   └── Model download instructions
│
├── docs/
│   └── screenshots/
│
├── .gitignore
└── README.md
```

_Update this structure to match the actual files in the repository._

## ⚙️ Current Development Status

- [x] Qualcomm QNN Execution Provider registration.
- [x] MobileNetV2 image classification with QNN.
- [x] Initial YOLO11 ONNX export.
- [x] YOLO11 quantization experiment.
- [x] Confirm YOLO execution on Qualcomm NPU.
- [x] Complete real-time webcam detection.
- [x] Complete CPU vs NPU benchmarking dashboard.
- [x] Finalize the web application.

## 📊 Performance

MobileNetV2 test measurements from an earlier experiment:

| Execution | Inference Time |
| --------- | -------------: |
| CPU       |       6.306 ms |
| NPU       |       0.935 ms |

These are previous test results, not guaranteed current benchmark results. Actual performance depends on the model, input, configuration, and test conditions.

## 🖥️ Installation

Clone the repository:

```bash
git clone https://github.com/pechettijogendra/snapdragon-npu-studio.git
cd snapdragon-npu-studio
```

Follow the installation instructions for the frontend and backend in their respective folders.

Use a compatible Windows ARM64 environment and Qualcomm QNN runtime configuration for local NPU execution.

Model files may need to be downloaded separately.

## 📸 Screenshots

Add screenshots of the actual running application in:

'docs/Screenshot 2026-12-25 194103.png'

## 🎯 Project Objective

To explore local AI inference and hardware acceleration using the Qualcomm Snapdragon NPU, while developing a practical computer vision application.

## 👨‍💻 Author

Developed as an independent AI/ML engineering project.also hand of AI

## ⚠️ Disclaimer

This is an independent project and is not an official Qualcomm application or product. Qualcomm and Snapdragon are trademarks of Qualcomm Incorporated or its subsidiaries.

---

**Build. Detect. Accelerate.**
