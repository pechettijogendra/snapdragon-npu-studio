
from ultralytics import YOLO

print("Downloading YOLO11l...")

model = YOLO("yolo11l.pt")

print("YOLO11l downloaded successfully!")
print("Model loaded:", model)
