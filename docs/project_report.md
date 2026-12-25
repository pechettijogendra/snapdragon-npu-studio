# Qualcomm Snapdragon NPU AI Lab

## Abstract

This project demonstrates local image classification and YOLO object detection on a Windows ARM64 laptop with a Qualcomm Snapdragon NPU. ONNX Runtime uses its QNN execution provider and HTP backend for NPU inference. A FastAPI dashboard supports image upload, webcam capture, bounding-box display, inference metrics, and CPU-versus-NPU benchmarking. NPU sessions disable CPU execution-provider fallback and are profile-checked at startup to avoid confusing provider registration with actual execution.

## Problem statement

Registering an accelerator provider does not prove that a neural-network graph executes on that accelerator. Unsupported operations or incorrect session configuration can result in CPU execution. The project therefore needs both a useful local vision interface and a repeatable way to verify provider placement and compare measured CPU/NPU latency.

## Objectives

- Preserve the existing MobileNetV2 QNN classification path.
- Run YOLO11n object detection through QNN on the Snapdragon NPU.
- Reject NPU startup if a strict QNN profile cannot be verified.
- Support image upload and browser webcam detection.
- Display boxes, labels, confidence, inference time, provider, and FPS.
- Benchmark CPU and NPU after warm-up runs and show measured results.

## Hardware and software

| Item | Configuration |
|---|---|
| Operating system | Windows 11 ARM64 |
| Python for inference | Python 3.12 ARM64 (`.venv-yolo312`) |
| ONNX Runtime | 1.32.0 |
| QNN package | `onnxruntime-qnn` 2.9.0 |
| YOLO model | YOLO11n QDQ ONNX, input `[1, 3, 640, 640]`, output `[1, 84, 8400]` |
| Classification model | `mobilenetv2-fixed.onnx` |
| Web stack | FastAPI, Uvicorn, browser HTML/CSS/JavaScript |

The model graph is a float32 input/output graph with quantize/dequantize operations and quantized internal parameters. ONNX checker validation passed. The strict QNN session initialized and executed on the installed HTP backend.

## Diagnosis of the CPU-only report

The historical `yolo_qnn_log.txt` records a session with only `CPUExecutionProvider` active and no provider configuration in its captured session options. The command in that log names `check_yolo.py`, but the current file only inspects ONNX tensor types and does not build an inference session. Consequently, that log is evidence of a CPU-only test invocation, not proof that the QDQ YOLO model is incompatible with QNN. A clean strict test with the existing QNN NPU device selection and absolute HTP backend path succeeded.

## Design and implementation

The browser sends image bytes to the local FastAPI server. The server decodes and preprocesses the image, then invokes either an explicit CPU session or a strict QNN NPU session. YOLO output is confidence-filtered, class-wise NMS is applied, and boxes are mapped from letterboxed model coordinates to the original image. MobileNet output is converted to top-five probabilities.

For each QNN session, the application:

1. Registers the installed QNN execution-provider library.
2. Selects devices that ONNX Runtime identifies as QNN NPU devices.
3. Uses the installed absolute QNN HTP backend path.
4. sets `session.disable_cpu_ep_fallback=1`.
5. Runs a verification inference and checks the ORT profile for QNN activity and absence of CPU provider activity.

This is stricter than checking `session.get_providers()`, which lists providers available to the session but does not indicate which provider executed a graph node.

## Results

Captured on the development laptop on 2026-12-25, using `images\dog.jpg`, 3 warm-up inferences, and 10 measured inferences per model/provider:

| Model | CPU average | CPU FPS | QNN NPU average | QNN NPU FPS | Approx. NPU speedup |
|---|---:|---:|---:|---:|---:|
| YOLO11n QDQ | 293.39 ms | 3.41 | 10.11 ms | 98.89 | 29.0x |
| MobileNetV2 | 4.73 ms | 211.46 | 0.96 ms | 1046.86 | 4.9x |

Session creation times for that benchmark run were 204.24 ms CPU / 4261.29 ms NPU for YOLO and 82.90 ms CPU / 1812.59 ms NPU for MobileNetV2. The app process reported 588.78 MB aggregate RSS with all sessions loaded.

YOLO strict execution evidence:

- CPU fallback was explicitly disabled.
- ORT placement output stated all optimized graph nodes were on `QNNExecutionProvider`; the QNN EP represented the graph as one fused node.
- ORT profiling recorded `{'QNNExecutionProvider': 1}` and no CPU provider event.
- An actual image inference returned a finite `[1, 84, 8400]` output and a `dog` detection.

These are a local sample benchmark and one-image functional check, not a dataset accuracy or mAP evaluation. Latency and FPS vary with device thermals, power mode, background load, and runtime state. First-run model initialization is substantially slower on NPU because the backend prepares the graph.

## Limitations and future work

- Physical webcam permissions and continuous camera performance must be confirmed on the target laptop.
- Accuracy should be evaluated on a representative labeled dataset; a single sample image is not an accuracy metric.
- CPU/NPU measurements are local and should be repeated under controlled power and thermal conditions for a formal report.
- Memory is reported as aggregate app RSS because per-model NPU memory is not isolated by the current dashboard.
- The web server binds to loopback for local use; deployment beyond the local machine requires additional security and configuration work.

## Conclusion

The YOLO11n QDQ model is executable on the Snapdragon QNN HTP path with CPU EP fallback disabled. The application preserves MobileNetV2 classification and adds local object detection, a browser dashboard, and repeated CPU/NPU measurements. The profile-based startup guard is the key reliability feature: if QNN execution is not observed, NPU mode is not reported as successful.
