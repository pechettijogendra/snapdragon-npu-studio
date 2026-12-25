
import onnxruntime as ort
import onnxruntime_qnn as qnn

print("ONNX Runtime:", ort.__version__)
print("QNN package:", qnn.__version__)

# Register Qualcomm QNN provider
ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path()
)

# Find available hardware devices
devices = ort.get_ep_devices()

print("\nDetected devices:")

for device in devices:
    print(
        "Provider:", device.ep_name,
        "| Hardware:", device.device.type
    )

# Select Qualcomm QNN devices
qnn_devices = [
    device for device in devices
    if device.ep_name == "QNNExecutionProvider"
]

if not qnn_devices:
    raise RuntimeError("QNN provider device not found!")

# Select NPU only
npu_devices = [
    device for device in qnn_devices
    if device.device.type == ort.OrtHardwareDeviceType.NPU
]

if not npu_devices:
    raise RuntimeError("Qualcomm NPU device not found!")

print("\nNPU device found!")

# Configure NPU backend
options = ort.SessionOptions()

options.add_session_config_entry(
    "session.disable_cpu_ep_fallback", "1"
)

options.add_provider_for_devices(
    npu_devices,
    {"backend_path": qnn.get_qnn_htp_path()}
)

print("\nLoading model on NPU...")

session = ort.InferenceSession(
    "models/mobilenetv2-fixed.onnx",
    sess_options=options
)

print("\nModel loaded!")

print("Active providers:", session.get_providers())

print("Input:", session.get_inputs()[0].shape)
print("Output:", session.get_outputs()[0].shape)
