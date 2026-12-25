import onnxruntime as ort
import onnxruntime_qnn as qnn

ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path()
)

options = ort.SessionOptions()
options.log_severity_level = 0
options.log_verbosity_level = 1

print("Testing YOLO on NPU...")

session = ort.InferenceSession(
    "models/yolo11n.qdq.onnx",
    sess_options=options,
    providers=[
        ("QNNExecutionProvider", {
            "backend_path": "QnnHtp.dll"
        }),
        "CPUExecutionProvider"
    ]
)

print("Active providers:", session.get_providers())