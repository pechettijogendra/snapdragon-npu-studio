from ultralytics import YOLO

print("Loading YOLO11n model...")

model = YOLO("models/yolo11n.pt")

print("Exporting to ONNX...")

model.export(
    format="onnx",
    imgsz=640,
    opset=17,
    simplify=False,
    dynamic=False,
    device="cpu"
)

print("ONNX export completed!")