
import json
import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn
from PIL import Image

MODEL_PATH = "models/mobilenetv2-fixed.onnx"
IMAGE_PATH = "images/dog.jpg"
LABEL_PATH = "imagenet_classes.txt"

# 1. Register Qualcomm QNN
ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path()
)

# 2. Find Qualcomm NPU
devices = ort.get_ep_devices()

npu_devices = [
    d for d in devices
    if d.ep_name == "QNNExecutionProvider"
    and d.device.type == ort.OrtHardwareDeviceType.NPU
]

if not npu_devices:
    raise RuntimeError("Qualcomm NPU not found!")

# 3. Configure NPU session
options = ort.SessionOptions()

options.add_session_config_entry(
    "session.disable_cpu_ep_fallback", "1"
)

options.enable_profiling = True

options.add_provider_for_devices(
    npu_devices,
    {"backend_path": qnn.get_qnn_htp_path()}
)

# 4. Load model
print("Loading model on Qualcomm NPU...")

session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=options
)

print("Model loaded!")
print("Active providers:", session.get_providers())

# 5. Load ImageNet labels
with open(LABEL_PATH, "r") as f:
    labels = [line.strip() for line in f.readlines()]

# 6. Prepare image
image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((224, 224))

image = np.asarray(image, dtype=np.float32) / 255.0

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

image = (image - mean) / std
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, axis=0)

# 7. Run inference
input_name = session.get_inputs()[0].name

print("\nRunning image inference...")

output = session.run(
    None,
    {input_name: image}
)

# 8. Calculate probabilities
scores = output[0][0]

exp_scores = np.exp(scores - np.max(scores))
probabilities = exp_scores / np.sum(exp_scores)

# 9. Display top 5 predictions
top5 = np.argsort(probabilities)[-5:][::-1]

print("\n========== TOP 5 PREDICTIONS ==========")

for index in top5:
    print(
        f"{labels[index]}: "
        f"{probabilities[index] * 100:.2f}%"
    )

# 10. Save execution profile
profile_path = session.end_profiling()

print("\nInference completed!")
print("Profile saved:", profile_path)

# 11. Check QNN execution
with open(profile_path, "r") as file:
    events = json.load(file)

provider_counts = {}

for event in events:
    provider = event.get("args", {}).get("provider")

    if provider:
        provider_counts[provider] = (
            provider_counts.get(provider, 0) + 1
        )

print("\nExecution provider activity:")

for provider, count in provider_counts.items():
    print(provider, ":", count, "events")
