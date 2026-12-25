# Architecture and workflow

## Runtime architecture

```mermaid
flowchart LR
    User[User in local browser]
    UI[Dashboard: upload, camera, metrics]
    API[FastAPI on 127.0.0.1]
    Prep[Image decode and preprocessing]
    Select{Requested execution mode}
    CPU[ONNX Runtime CPUExecutionProvider]
    Guard[Strict QNN session<br/>CPU EP fallback disabled]
    QNN[QNNExecutionProvider]
    HTP[QNN HTP backend]
    NPU[Snapdragon NPU]
    Post[YOLO decode and NMS<br/>or MobileNet top-5]
    Result[JSON results, overlay, timing, FPS]
    Bench[Warm-up and repeated CPU/NPU benchmark]

    User --> UI --> API --> Prep --> Select
    Select -->|CPU| CPU
    Select -->|NPU| Guard --> QNN --> HTP --> NPU
    CPU --> Post
    NPU --> Post
    Post --> Result --> UI
    API --> Bench
    Bench --> CPU
    Bench --> Guard
```

NPU sessions are built from ONNX Runtime's QNN NPU device list and the installed absolute HTP backend path. The app sets `session.disable_cpu_ep_fallback=1`; after a verification inference, it reads the ONNX Runtime profile and refuses to continue unless it sees QNN provider activity and no CPU provider activity.

The browser uses `getUserMedia` for webcam capture and posts one frame at a time to the local API. Preprocessing, inference, and postprocessing run locally; the browser draws returned detections on a canvas.

## Image detection workflow

1. Read the uploaded image or capture a webcam frame.
2. Convert to RGB, preserve aspect ratio, resize to 640x640, and pad with RGB `(114, 114, 114)`.
3. Convert to float32 NCHW and scale pixels to `[0, 1]`.
4. Run `models\yolo11n.qdq.onnx` through the selected CPU or strict QNN session.
5. Interpret the `[1, 84, 8400]` output as four box values and 80 class scores per candidate.
6. Apply confidence filtering and class-wise non-maximum suppression.
7. Undo letterboxing, clip boxes to original image dimensions, and return class names, confidence, and coordinates.
8. Draw boxes and labels in the browser and display the measured inference time and provider.

## Classification workflow

1. Convert the image to RGB and resize to 224x224.
2. Apply ImageNet mean/std normalization and convert to float32 NCHW.
3. Run `models\mobilenetv2-fixed.onnx` on CPU or the strict QNN session.
4. Apply softmax, return the top five ImageNet labels, and display measured inference time/provider.

## Benchmark workflow

For each model and provider, the dashboard performs 3 warm-up inferences and 10 timed inferences against the same sample image. It reports mean, median, minimum, maximum, derived FPS, session load time, and aggregate process RSS. The NPU measurements use the strict QNN session; the CPU measurements explicitly select `CPUExecutionProvider`.
