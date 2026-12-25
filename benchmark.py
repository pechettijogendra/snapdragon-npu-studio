
import time
import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn
from PIL import Image

MODEL_PATH = "models/mobilenetv2-fixed.onnx"
IMAGE_PATH = "images/dog.jpg"

WARMUP_RUNS = 10
TEST_RUNS = 50

# Prepare image
image = Image.open(IMAGE_PATH).convert("RGB")
image = image.resize((224, 224))

image = np.asarray(image, dtype=np.float32) / 255.0

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

image = (image - mean) / std
image = np.transpose(image, (2, 0, 1))
image = np.expand_dims(image, axis=0)

# Register QNN
ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path()
)

print("Creating CPU session...")

cpu_options = ort.SessionOptions()

cpu_session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=cpu_options,
    providers=["CPUExecutionProvider"]
)

# Find NPU
devices = ort.get_ep_devices()

npu_devices = [
    d for d in devices
    if d.ep_name == "QNNExecutionProvider"
    and d.device.type == ort.OrtHardwareDeviceType.NPU
]

if not npu_devices:
    raise RuntimeError("Qualcomm NPU not found!")

print("Creating NPU session...")

npu_options = ort.SessionOptions()

npu_options.add_session_config_entry(
    "session.disable_cpu_ep_fallback", "1"
)

npu_options.add_provider_for_devices(
    npu_devices,
    {"backend_path": qnn.get_qnn_htp_path()}
)

npu_session = ort.InferenceSession(
    MODEL_PATH,
    sess_options=npu_options
)

input_name = cpu_session.get_inputs()[0].name

# Warm-up
print("\nWarming up CPU...")
for _ in range(WARMUP_RUNS):
    cpu_session.run(None, {input_name: image})

print("Warming up NPU...")
for _ in range(WARMUP_RUNS):
    npu_session.run(None, {input_name: image})

# CPU benchmark
print("\nBenchmarking CPU...")

cpu_times = []

for i in range(TEST_RUNS):
    start = time.perf_counter()

    cpu_session.run(None, {input_name: image})

    end = time.perf_counter()
    cpu_times.append((end - start) * 1000)

# NPU benchmark
print("Benchmarking NPU...")

npu_times = []

for i in range(TEST_RUNS):
    start = time.perf_counter()

    npu_session.run(None, {input_name: image})

    end = time.perf_counter()
    npu_times.append((end - start) * 1000)

# Results
cpu_avg = np.mean(cpu_times)
npu_avg = np.mean(npu_times)

print("\n========== BENCHMARK RESULTS ==========")

print("\nCPU:")
print(f"Average: {cpu_avg:.3f} ms")
print(f"Fastest: {min(cpu_times):.3f} ms")
print(f"Slowest: {max(cpu_times):.3f} ms")

print("\nQUALCOMM NPU:")
print(f"Average: {npu_avg:.3f} ms")
print(f"Fastest: {min(npu_times):.3f} ms")
print(f"Slowest: {max(npu_times):.3f} ms")

print("\n========== COMPARISON ==========")

if npu_avg < cpu_avg:
    print(f"NPU is {cpu_avg / npu_avg:.2f}x faster")
elif cpu_avg < npu_avg:
    print(f"CPU is {npu_avg / cpu_avg:.2f}x faster")
else:
    print("Both have approximately equal average latency.")

print("\nBenchmark completed!")
