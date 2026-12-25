# Viva questions and answers

### 1. What is the objective of this project?

To run image classification and YOLO object detection locally on a Qualcomm Snapdragon NPU, and to compare measured NPU and CPU inference performance.

### 2. What is ONNX Runtime?

ONNX Runtime is an inference engine that loads ONNX models and delegates model operations to execution providers such as CPU or Qualcomm QNN.

### 3. What is QNNExecutionProvider?

It is the ONNX Runtime execution provider that connects supported ONNX graphs to Qualcomm's AI/QNN runtime. This project selects a QNN NPU device and the QNN HTP backend.

### 4. Why is provider registration not proof of NPU execution?

Registration only makes a provider available. The session may still place graph nodes on CPU. This project disables CPU EP fallback and checks the executed provider in the ONNX Runtime profile.

### 5. How does the project prevent silent CPU fallback?

NPU sessions set `session.disable_cpu_ep_fallback=1`. At startup, a verification inference must produce a QNN provider event and must not produce a CPU provider event; otherwise startup fails.

### 6. What does HTP mean here?

HTP is Qualcomm's Hexagon Tensor Processor backend used by QNN to target the Snapdragon NPU.

### 7. What is the YOLO model input and output?

The checked YOLO11n QDQ ONNX model accepts float32 `[1, 3, 640, 640]` and returns float32 `[1, 84, 8400]`. Each candidate contains four box values and 80 COCO class scores.

### 8. Why is letterboxing used?

Letterboxing resizes an image while preserving its aspect ratio and pads it to the model's fixed input size. The inverse scale and padding are applied to map predicted boxes back onto the original image.

### 9. What is non-maximum suppression?

NMS removes overlapping boxes for the same class, keeping higher-confidence predictions so one object is not reported many times.

### 10. How is FPS calculated?

For average inference latency in milliseconds, the dashboard derives inference FPS as `1000 / average_latency_ms`. Live webcam FPS is based on the time between completed frame requests.

### 11. How is the CPU/NPU benchmark performed?

Each model/provider pair uses the same sample image, performs 3 warm-up inferences, then times 10 additional runs. The dashboard reports average and other latency statistics, derived FPS, model session load time, and aggregate app memory.

### 12. What do the benchmark results show?

In the recorded run, YOLO averaged 293.39 ms on CPU and 10.11 ms on QNN NPU; MobileNetV2 averaged 4.73 ms on CPU and 0.96 ms on QNN NPU. These are device-specific sample measurements, not universal guarantees.

### 13. Why can NPU model loading take longer than CPU loading?

The QNN backend must prepare/compile the graph and initialize the HTP context. This startup cost is separate from steady-state inference latency.

### 14. What does quantization do?

Quantization represents model weights and/or activations using lower-precision values to reduce compute and memory requirements. The QDQ ONNX graph keeps explicit quantize/dequantize operations around quantized portions.

### 15. What is a limitation of the current evaluation?

The benchmark uses one sample image and does not measure dataset-level accuracy or mAP. Webcam access also depends on local browser permission and must be validated on the target laptop.
