import ast
import io
import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn
import psutil
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST_DIR = BASE_DIR / "frontend" / "dist"
MODELS_DIR = BASE_DIR / "models"
YOLO_MODEL_PATH = BASE_DIR / "models" / "yolo11n.qdq.onnx"
CLASSIFICATION_MODEL_PATH = BASE_DIR / "models" / "mobilenetv2-fixed.onnx"
CLASSIFICATION_LABELS_PATH = BASE_DIR / "imagenet_classes.txt"
SAMPLE_IMAGE_PATH = BASE_DIR / "images" / "dog.jpg"

IMAGE_SIZE = 640
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
MAX_DETECTIONS = 100
BENCHMARK_WARMUPS = 3
BENCHMARK_RUNS = 10


def _read_model_names(model_path: Path) -> dict[int, str]:
    model = ort.InferenceSession(
        str(model_path),
        providers=["CPUExecutionProvider"],
    )
    metadata = model.get_modelmeta().custom_metadata_map
    names_value = metadata.get("names")
    if not names_value:
        raise RuntimeError(f"YOLO model has no class-name metadata: {model_path}")
    names = ast.literal_eval(names_value)
    if not isinstance(names, dict):
        raise RuntimeError("YOLO class-name metadata is not a dictionary")
    return {int(index): str(name) for index, name in names.items()}


def _load_classification_labels() -> list[str]:
    with CLASSIFICATION_LABELS_PATH.open("r", encoding="utf-8") as file:
        labels = [line.strip() for line in file if line.strip()]
    if not labels:
        raise RuntimeError(f"No classification labels found: {CLASSIFICATION_LABELS_PATH}")
    return labels


def _create_cpu_session(model_path: Path) -> tuple[ort.InferenceSession, float]:
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    start = time.perf_counter()
    session = ort.InferenceSession(
        str(model_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )
    return session, (time.perf_counter() - start) * 1000


def _create_verified_npu_session(
    model_path: Path,
    sample: np.ndarray,
) -> tuple[ort.InferenceSession, float, dict[str, int]]:
    devices = [
        device
        for device in ort.get_ep_devices()
        if device.ep_name == "QNNExecutionProvider"
        and device.device.type == ort.OrtHardwareDeviceType.NPU
    ]
    if not devices:
        raise RuntimeError("ONNX Runtime did not report a Qualcomm QNN NPU device")

    options = ort.SessionOptions()
    options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    options.enable_profiling = True
    options.profile_file_prefix = str(
        Path(tempfile.gettempdir()) / f"npu_ai_lab_{uuid.uuid4().hex}"
    )
    options.add_provider_for_devices(
        devices,
        {"backend_path": qnn.get_qnn_htp_path()},
    )

    start = time.perf_counter()
    session = ort.InferenceSession(str(model_path), sess_options=options)
    load_ms = (time.perf_counter() - start) * 1000

    profile_path: str | None = None
    try:
        input_name = session.get_inputs()[0].name
        session.run(None, {input_name: sample})
        profile_path = session.end_profiling()
        events = json.loads(Path(profile_path).read_text(encoding="utf-8"))
        provider_counts: dict[str, int] = {}
        for event in events:
            provider = event.get("args", {}).get("provider")
            if provider:
                provider_counts[provider] = provider_counts.get(provider, 0) + 1

        if provider_counts.get("QNNExecutionProvider", 0) == 0:
            raise RuntimeError(
                f"QNN profile contains no QNN execution event: {provider_counts}"
            )
        if provider_counts.get("CPUExecutionProvider", 0):
            raise RuntimeError(
                f"CPU execution appeared in the strict QNN profile: {provider_counts}"
            )
        return session, load_ms, provider_counts
    finally:
        if profile_path:
            Path(profile_path).unlink(missing_ok=True)


def _prepare_classification(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    tensor = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tensor = (tensor - mean) / std
    return np.expand_dims(tensor.transpose(2, 0, 1), axis=0).astype(np.float32)


def _prepare_yolo(image: Image.Image) -> tuple[np.ndarray, float, int, int]:
    image = image.convert("RGB")
    original_width, original_height = image.size
    scale = min(IMAGE_SIZE / original_width, IMAGE_SIZE / original_height)
    resized_width = round(original_width * scale)
    resized_height = round(original_height * scale)
    resized = image.resize(
        (resized_width, resized_height),
        Image.Resampling.BILINEAR,
    )
    pad_left = (IMAGE_SIZE - resized_width) // 2
    pad_top = (IMAGE_SIZE - resized_height) // 2
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (114, 114, 114))
    canvas.paste(resized, (pad_left, pad_top))
    tensor = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = tensor.transpose(2, 0, 1)[None].astype(np.float32)
    return tensor, scale, pad_left, pad_top


def _nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> list[int]:
    order = np.argsort(scores)[::-1]
    keep: list[int] = []
    while order.size:
        current = int(order[0])
        keep.append(current)
        if order.size == 1 or len(keep) >= MAX_DETECTIONS:
            break
        remaining = order[1:]
        left = np.maximum(boxes[current, 0], boxes[remaining, 0])
        top = np.maximum(boxes[current, 1], boxes[remaining, 1])
        right = np.minimum(boxes[current, 2], boxes[remaining, 2])
        bottom = np.minimum(boxes[current, 3], boxes[remaining, 3])
        intersection = np.maximum(0, right - left) * np.maximum(0, bottom - top)
        current_area = max(0, boxes[current, 2] - boxes[current, 0]) * max(
            0, boxes[current, 3] - boxes[current, 1]
        )
        remaining_area = np.maximum(0, boxes[remaining, 2] - boxes[remaining, 0]) * (
            np.maximum(0, boxes[remaining, 3] - boxes[remaining, 1])
        )
        union = current_area + remaining_area - intersection
        iou = np.divide(
            intersection,
            union,
            out=np.zeros_like(intersection, dtype=np.float32),
            where=union > 0,
        )
        order = remaining[iou <= threshold]
    return keep


def _decode_yolo(
    output: np.ndarray,
    image_size: tuple[int, int],
    scale: float,
    pad_left: int,
    pad_top: int,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> list[dict[str, Any]]:
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] < 5:
        raise RuntimeError(f"Unexpected YOLO output shape: {output.shape}")

    predictions = output[0].T
    boxes_xywh = predictions[:, :4]
    class_scores = predictions[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    scores = class_scores[np.arange(class_scores.shape[0]), class_ids]
    candidate_indices = np.flatnonzero(scores >= confidence_threshold)
    if not candidate_indices.size:
        return []

    if candidate_indices.size > 300:
        best = np.argpartition(scores[candidate_indices], -300)[-300:]
        candidate_indices = candidate_indices[best]

    selected_scores = scores[candidate_indices]
    selected_classes = class_ids[candidate_indices]
    selected_xywh = boxes_xywh[candidate_indices]
    boxes = np.empty_like(selected_xywh)
    boxes[:, 0] = selected_xywh[:, 0] - selected_xywh[:, 2] / 2
    boxes[:, 1] = selected_xywh[:, 1] - selected_xywh[:, 3] / 2
    boxes[:, 2] = selected_xywh[:, 0] + selected_xywh[:, 2] / 2
    boxes[:, 3] = selected_xywh[:, 1] + selected_xywh[:, 3] / 2

    kept_indices: list[int] = []
    for class_id in np.unique(selected_classes):
        class_indices = np.flatnonzero(selected_classes == class_id)
        class_kept = _nms(
            boxes[class_indices],
            selected_scores[class_indices],
            IOU_THRESHOLD,
        )
        kept_indices.extend(class_indices[class_kept].tolist())

    kept_indices.sort(key=lambda index: float(selected_scores[index]), reverse=True)
    original_width, original_height = image_size
    detections = []
    for index in kept_indices[:MAX_DETECTIONS]:
        x1 = (float(boxes[index, 0]) - pad_left) / scale
        y1 = (float(boxes[index, 1]) - pad_top) / scale
        x2 = (float(boxes[index, 2]) - pad_left) / scale
        y2 = (float(boxes[index, 3]) - pad_top) / scale
        x1 = min(max(x1, 0.0), float(original_width))
        y1 = min(max(y1, 0.0), float(original_height))
        x2 = min(max(x2, 0.0), float(original_width))
        y2 = min(max(y2, 0.0), float(original_height))
        detections.append(
            {
                "class_id": int(selected_classes[index]),
                "label": YOLO_NAMES[int(selected_classes[index])],
                "confidence": round(float(selected_scores[index]), 4),
                "box": [
                    round(x1, 2),
                    round(y1, 2),
                    round(x2, 2),
                    round(y2, 2),
                ],
            }
        )
    return detections


def _open_uploaded_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Image.DecompressionBombError as exc:
        raise HTTPException(
            status_code=413,
            detail="Image dimensions exceed the safe decoding limit",
        ) from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image") from exc
    if image.width * image.height > 40_000_000:
        raise HTTPException(status_code=413, detail="Image dimensions exceed the 40-megapixel limit")
    return image.convert("RGB")


def _get_session(mode: str, task: str) -> tuple[ort.InferenceSession, str]:
    if mode not in {"npu", "cpu"}:
        raise HTTPException(status_code=400, detail="mode must be 'npu' or 'cpu'")
    if task == "detect":
        return (YOLO_NPU_SESSION, "QNNExecutionProvider (strict)") if mode == "npu" else (
            YOLO_CPU_SESSION,
            "CPUExecutionProvider",
        )
    return (
        (CLASSIFICATION_NPU_SESSION, "QNNExecutionProvider (strict)")
        if mode == "npu"
        else (CLASSIFICATION_CPU_SESSION, "CPUExecutionProvider")
    )


def _run_detection(
    image: Image.Image,
    mode: str,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
) -> dict[str, Any]:
    session, provider = _get_session(mode, "detect")
    tensor, scale, pad_left, pad_top = _prepare_yolo(image)
    input_name = session.get_inputs()[0].name
    start = time.perf_counter()
    if mode == "npu":
        with NPU_LOCK:
            output = session.run(None, {input_name: tensor})[0]
    else:
        output = session.run(None, {input_name: tensor})[0]
    inference_ms = (time.perf_counter() - start) * 1000
    detections = _decode_yolo(
        output,
        image.size,
        scale,
        pad_left,
        pad_top,
        confidence_threshold,
    )
    return {
        "task": "detection",
        "mode": mode,
        "provider": provider,
        "inference_ms": round(inference_ms, 2),
        "fps": round(1000 / inference_ms, 2) if inference_ms > 0 else None,
        "image_size": {"width": image.width, "height": image.height},
        "detections": detections,
    }


def _run_classification(image: Image.Image, mode: str) -> dict[str, Any]:
    session, provider = _get_session(mode, "classify")
    tensor = _prepare_classification(image)
    input_name = session.get_inputs()[0].name
    start = time.perf_counter()
    if mode == "npu":
        with NPU_LOCK:
            output = session.run(None, {input_name: tensor})[0][0]
    else:
        output = session.run(None, {input_name: tensor})[0][0]
    inference_ms = (time.perf_counter() - start) * 1000
    shifted = output - np.max(output)
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities)
    top_indices = np.argsort(probabilities)[-5:][::-1]
    predictions = [
        {
            "label": CLASSIFICATION_LABELS[int(index)],
            "confidence": round(float(probabilities[index]) * 100, 2),
        }
        for index in top_indices
    ]
    return {
        "task": "classification",
        "mode": mode,
        "provider": provider,
        "inference_ms": round(inference_ms, 2),
        "fps": round(1000 / inference_ms, 2) if inference_ms > 0 else None,
        "predictions": predictions,
    }


def _benchmark_session(
    session: ort.InferenceSession,
    input_tensor: np.ndarray,
    mode: str,
) -> dict[str, Any]:
    input_name = session.get_inputs()[0].name
    run_lock = NPU_LOCK if mode == "npu" else None
    if run_lock:
        run_lock.acquire()
    try:
        for _ in range(BENCHMARK_WARMUPS):
            session.run(None, {input_name: input_tensor})
        durations = []
        for _ in range(BENCHMARK_RUNS):
            start = time.perf_counter()
            session.run(None, {input_name: input_tensor})
            durations.append((time.perf_counter() - start) * 1000)
    finally:
        if run_lock:
            run_lock.release()
    average_ms = float(np.mean(durations))
    return {
        "average_ms": round(average_ms, 2),
        "median_ms": round(float(np.median(durations)), 2),
        "min_ms": round(float(np.min(durations)), 2),
        "max_ms": round(float(np.max(durations)), 2),
        "fps": round(1000 / average_ms, 2) if average_ms > 0 else 0,
        "runs": BENCHMARK_RUNS,
        "warmups": BENCHMARK_WARMUPS,
        "samples_ms": [round(duration, 2) for duration in durations],
    }


print("Registering Qualcomm QNN provider...")
ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path(),
)

YOLO_NAMES = _read_model_names(YOLO_MODEL_PATH)
CLASSIFICATION_LABELS = _load_classification_labels()
NPU_LOCK = threading.Lock()

print("Loading YOLO CPU session...")
YOLO_CPU_SESSION, YOLO_CPU_LOAD_MS = _create_cpu_session(YOLO_MODEL_PATH)
print("Loading strict YOLO QNN NPU session...")
YOLO_NPU_SESSION, YOLO_NPU_LOAD_MS, YOLO_NPU_PROFILE = _create_verified_npu_session(
    YOLO_MODEL_PATH,
    np.zeros((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32),
)

print("Loading MobileNetV2 CPU session...")
CLASSIFICATION_CPU_SESSION, CLASSIFICATION_CPU_LOAD_MS = _create_cpu_session(
    CLASSIFICATION_MODEL_PATH
)
print("Loading strict MobileNetV2 QNN NPU session...")
CLASSIFICATION_NPU_SESSION, CLASSIFICATION_NPU_LOAD_MS, CLASSIFICATION_NPU_PROFILE = (
    _create_verified_npu_session(
        CLASSIFICATION_MODEL_PATH,
        np.zeros((1, 3, 224, 224), dtype=np.float32),
    )
)

print("YOLO QNN profile:", YOLO_NPU_PROFILE)
print("MobileNetV2 QNN profile:", CLASSIFICATION_NPU_PROFILE)

app = FastAPI(title="Snapdragon NPU AI Lab")
app.mount(
    "/static",
    StaticFiles(directory=BASE_DIR / "static"),
    name="static",
)
if (FRONTEND_DIST_DIR / "assets").is_dir():
    app.mount(
        "/assets",
        StaticFiles(directory=FRONTEND_DIST_DIR / "assets"),
        name="frontend-assets",
    )
if (FRONTEND_DIST_DIR / "vendor").is_dir():
    app.mount(
        "/vendor",
        StaticFiles(directory=FRONTEND_DIST_DIR / "vendor"),
        name="frontend-vendor",
    )
if (FRONTEND_DIST_DIR / "brand").is_dir():
    app.mount(
        "/brand",
        StaticFiles(directory=FRONTEND_DIST_DIR / "brand"),
        name="frontend-brand",
    )


@app.get("/", response_class=HTMLResponse)
def home() -> str:
    react_index = FRONTEND_DIST_DIR / "index.html"
    if react_index.is_file():
        return react_index.read_text(encoding="utf-8")
    return DASHBOARD_HTML


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ready",
        "frontend": "react" if (FRONTEND_DIST_DIR / "index.html").is_file() else "legacy",
        "yolo": {
            "npu_provider": "QNNExecutionProvider",
            "npu_profile": YOLO_NPU_PROFILE,
            "npu_load_ms": round(YOLO_NPU_LOAD_MS, 2),
            "cpu_load_ms": round(YOLO_CPU_LOAD_MS, 2),
        },
        "classification": {
            "npu_provider": "QNNExecutionProvider",
            "npu_profile": CLASSIFICATION_NPU_PROFILE,
            "npu_load_ms": round(CLASSIFICATION_NPU_LOAD_MS, 2),
            "cpu_load_ms": round(CLASSIFICATION_CPU_LOAD_MS, 2),
        },
        "cpu_fallback_disabled_for_npu": True,
    }


@app.get("/api/system")
def system_status() -> dict[str, Any]:
    memory = psutil.virtual_memory()
    return {
        "cpu_usage_percent": round(psutil.cpu_percent(interval=0.1), 1),
        "memory_total_mb": round(memory.total / (1024 * 1024), 2),
        "memory_available_mb": round(memory.available / (1024 * 1024), 2),
        "process_rss_mb": round(
            psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
            2,
        ),
        "npu_utilization_percent": None,
        "npu_utilization_note": "Hardware utilization data unavailable.",
    }


@app.get("/api/models")
def models() -> dict[str, Any]:
    loaded_models = {
        YOLO_MODEL_PATH.resolve(): {
            "task": "object detection",
            "sessions": {
                "cpu": YOLO_CPU_SESSION,
                "qnn": YOLO_NPU_SESSION,
            },
            "qnn_profile": YOLO_NPU_PROFILE,
        },
        CLASSIFICATION_MODEL_PATH.resolve(): {
            "task": "image classification",
            "sessions": {
                "cpu": CLASSIFICATION_CPU_SESSION,
                "qnn": CLASSIFICATION_NPU_SESSION,
            },
            "qnn_profile": CLASSIFICATION_NPU_PROFILE,
        },
    }
    found_models = []
    if MODELS_DIR.is_dir():
        for model_path in sorted(MODELS_DIR.iterdir()):
            if not model_path.is_file() or model_path.suffix.lower() not in {".onnx", ".pt"}:
                continue
            loaded = loaded_models.get(model_path.resolve())
            entry: dict[str, Any] = {
                "name": model_path.stem,
                "filename": model_path.name,
                "format": model_path.suffix.lstrip(".").upper(),
                "size_bytes": model_path.stat().st_size,
                "task": loaded["task"] if loaded else (
                    "image classification"
                    if "cls" in model_path.stem.lower()
                    else "object detection"
                    if "yolo" in model_path.stem.lower()
                    else "unknown"
                ),
                "loaded": loaded is not None,
                "loaded_modes": list(loaded["sessions"]) if loaded else [],
                "qnn_profile": loaded["qnn_profile"] if loaded else None,
                "input": None,
                "output": None,
            }
            if loaded:
                session = loaded["sessions"]["qnn"]
                entry["input"] = [
                    {
                        "name": item.name,
                        "shape": item.shape,
                        "type": item.type,
                    }
                    for item in session.get_inputs()
                ]
                entry["output"] = [
                    {
                        "name": item.name,
                        "shape": item.shape,
                        "type": item.type,
                    }
                    for item in session.get_outputs()
                ]
            found_models.append(entry)
    return {"models": found_models}


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    mode: str = "npu",
    confidence_threshold: float = Query(
        CONFIDENCE_THRESHOLD,
        ge=0.0,
        le=1.0,
    ),
) -> dict[str, Any]:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 20 MB limit")
    image = _open_uploaded_image(contents)
    return _run_detection(image, mode, confidence_threshold)


@app.post("/api/classify")
async def classify(
    file: UploadFile = File(...),
    mode: str = "npu",
) -> dict[str, Any]:
    contents = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image upload exceeds the 20 MB limit")
    image = _open_uploaded_image(contents)
    return _run_classification(image, mode)


@app.post("/api/benchmark")
def benchmark() -> dict[str, Any]:
    try:
        sample = Image.open(SAMPLE_IMAGE_PATH).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise RuntimeError(f"Cannot load benchmark image: {SAMPLE_IMAGE_PATH}") from exc

    yolo_input, _, _, _ = _prepare_yolo(sample)
    classification_input = _prepare_classification(sample)
    results = {
        "settings": {
            "warmups": BENCHMARK_WARMUPS,
            "runs": BENCHMARK_RUNS,
            "memory_note": "Process RSS is aggregate memory for this app, not per model.",
        },
        "models": {
            "YOLO11n": {
                "cpu_load_ms": round(YOLO_CPU_LOAD_MS, 2),
                "npu_load_ms": round(YOLO_NPU_LOAD_MS, 2),
                "cpu": _benchmark_session(YOLO_CPU_SESSION, yolo_input, "cpu"),
                "npu": _benchmark_session(YOLO_NPU_SESSION, yolo_input, "npu"),
            },
            "MobileNetV2": {
                "cpu_load_ms": round(CLASSIFICATION_CPU_LOAD_MS, 2),
                "npu_load_ms": round(CLASSIFICATION_NPU_LOAD_MS, 2),
                "cpu": _benchmark_session(
                    CLASSIFICATION_CPU_SESSION,
                    classification_input,
                    "cpu",
                ),
                "npu": _benchmark_session(
                    CLASSIFICATION_NPU_SESSION,
                    classification_input,
                    "npu",
                ),
            },
        },
        "process_rss_mb": round(
            psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024),
            2,
        ),
    }
    return results


DASHBOARD_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Snapdragon NPU AI Lab</title>
<link rel="stylesheet" href="/static/vendor/lenis.css">
<style>
:root{color-scheme:dark;--bg:#090a0e;--panel:rgba(22,23,29,.76);--line:rgba(255,255,255,.12);--text:#f4f4f6;--muted:#a1a2ab;--red:#e31837;--red-dark:#ad1027;--red-soft:rgba(227,24,55,.14);--surface:rgba(255,255,255,.055);--surface-muted:rgba(255,255,255,.045)}
*{box-sizing:border-box}html{scroll-behavior:auto}body{margin:0;min-height:100vh;overflow-x:hidden;background:radial-gradient(ellipse at 82% -8%,rgba(227,24,55,.22),transparent 35%),radial-gradient(ellipse at 0% 40%,rgba(255,255,255,.045),transparent 38%),var(--bg);color:var(--text);font:15px/1.5 "Segoe UI",Arial,sans-serif}
header{position:sticky;top:0;z-index:10;background:rgba(10,10,14,.72);backdrop-filter:blur(22px) saturate(150%);border-bottom:1px solid var(--line);padding:20px max(5vw,20px);display:flex;align-items:center;justify-content:space-between;gap:20px;box-shadow:0 8px 28px #0005}
.brand{display:flex;align-items:center;gap:13px}.mark{width:46px;height:46px;border-radius:16px;background:linear-gradient(145deg,#fa314c,#a90d27);display:grid;place-items:center;color:#fff;font-weight:900;font-size:12px;letter-spacing:.07em;box-shadow:0 8px 26px rgba(227,24,55,.28),inset 0 1px 0 #ffffff55}
h1{font-size:20px;margin:0;letter-spacing:.03em}header p{margin:3px 0 0;color:var(--muted);font-size:13px}.pill{border:1px solid rgba(227,24,55,.34);background:rgba(227,24,55,.12);backdrop-filter:blur(14px);color:#ffabb7;border-radius:100px;padding:7px 12px;font-size:12px;box-shadow:inset 0 1px 0 #ffffff12}
main{max-width:1280px;margin:28px auto;padding:0 22px 50px}.toolbar{display:flex;justify-content:space-between;align-items:center;margin-bottom:18px;gap:18px;flex-wrap:wrap}
.toolbar h2{font-size:18px;margin:0}.toolbar p{color:var(--muted);margin:3px 0 0;font-size:13px}.select-row{display:flex;gap:9px;align-items:center}
select,button{font:inherit;border:1px solid var(--line);border-radius:12px;padding:10px 13px;background:var(--surface);color:var(--text);box-shadow:inset 0 1px 0 #ffffff12}
button{cursor:pointer;transition:transform .18s,border-color .18s,background-color .18s,box-shadow .18s}button:hover{border-color:rgba(227,24,55,.55);transform:translateY(-1px);box-shadow:0 8px 24px #0003,inset 0 1px 0 #ffffff18}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid #e318374d;outline-offset:2px}button:disabled{opacity:.55;cursor:not-allowed;transform:none}button.primary{background:linear-gradient(135deg,#f12a45,#b9102a);color:#fff;border-color:#ed2942;font-weight:700;box-shadow:0 8px 26px rgba(227,24,55,.25),inset 0 1px 0 #ffffff55}button.primary:hover{background:linear-gradient(135deg,#ff3852,#c31430);border-color:#ff5367;box-shadow:0 10px 32px rgba(227,24,55,.36),inset 0 1px 0 #ffffff66}
.layout{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(300px,.8fr);gap:17px}.card{background:linear-gradient(145deg,rgba(255,255,255,.105),rgba(255,255,255,.035));backdrop-filter:blur(22px) saturate(145%);border:1px solid rgba(255,255,255,.13);border-radius:19px;padding:19px;box-shadow:0 18px 48px #0006,inset 0 1px 0 #ffffff1a}
.card h3{margin:0 0 13px;font-size:15px}.stage{position:relative;width:100%;min-height:290px;aspect-ratio:16/10;background:radial-gradient(ellipse at 50% 0%,rgba(255,255,255,.055),transparent 60%),rgba(8,9,13,.78);border:1px dashed rgba(255,255,255,.19);border-radius:15px;overflow:hidden;display:grid;place-items:center;box-shadow:inset 0 10px 45px #0005}
#outputCanvas{max-width:100%;max-height:58vh;object-fit:contain;display:none}#emptyState{text-align:center;color:var(--muted);padding:30px}
.controls{display:flex;gap:9px;align-items:center;flex-wrap:wrap;margin-top:13px}.file-input{position:absolute;width:1px;height:1px;padding:0;margin:-1px;overflow:hidden;clip:rect(0,0,0,0);clip-path:inset(50%);white-space:nowrap;border:0}.upload-button{display:inline-flex;align-items:center;justify-content:center;cursor:pointer;font:inherit;border:1px solid var(--line);border-radius:12px;padding:10px 13px;background:var(--surface);color:var(--text);transition:transform .18s,border-color .18s;box-shadow:inset 0 1px 0 #ffffff12}.upload-button:hover{border-color:rgba(227,24,55,.55);transform:translateY(-1px)}.file-input:focus-visible+.upload-button{outline:3px solid #e318374d;outline-offset:2px}.file-name{max-width:220px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;color:var(--muted);font-size:13px}#cameraVideo{display:none}
.subtle{font-size:12px;color:var(--muted);margin:9px 0 0}.status{margin-top:12px;color:#ff7786;font-size:13px;min-height:20px}.status.error{color:#ff9aa5}
.metric-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}.metric{border:1px solid rgba(255,255,255,.1);border-radius:14px;padding:13px;background:linear-gradient(145deg,rgba(255,255,255,.07),rgba(255,255,255,.025));box-shadow:inset 0 1px 0 #ffffff0f}.metric span{display:block;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.06em}.metric strong{display:block;font-size:21px;margin-top:5px}
#results{margin-top:15px;display:grid;gap:7px;max-height:230px;overflow:auto}.result{display:flex;justify-content:space-between;gap:10px;padding:9px 10px;border-radius:10px;background:rgba(255,255,255,.055);border:1px solid rgba(255,255,255,.07);font-size:13px}
.benchmark{margin-top:17px}.benchmark-head{display:flex;justify-content:space-between;align-items:center;gap:10px}.bench-table{width:100%;border-collapse:collapse;margin-top:12px;font-size:13px}.bench-table th,.bench-table td{text-align:left;padding:9px;border-bottom:1px solid var(--line)}.bench-table th{color:var(--muted);font-weight:500}.bench-empty{color:var(--muted);font-size:13px;margin:12px 0 0}
.footer{margin-top:16px;color:var(--muted);font-size:12px}
@media(max-width:850px){.layout{grid-template-columns:1fr}header{align-items:flex-start}.pill{display:none}.stage{min-height:220px}}
</style>
</head>
<body>
<header><div class="brand"><div class="mark" aria-hidden="true">NPU</div><div><h1>SNAPDRAGON NPU AI LAB</h1><p>Local vision inference · Qualcomm QNN · ONNX Runtime</p></div></div><div class="pill" id="healthPill">Checking strict QNN status…</div></header>
<main>
<div class="toolbar"><div><h2>Vision dashboard</h2><p>Choose a task, select CPU or verified QNN NPU, then upload an image or start the camera.</p></div><div class="select-row"><label for="taskMode">Task</label><select id="taskMode"><option value="detect">YOLO object detection</option><option value="classify">MobileNetV2 classification</option></select><label for="providerMode">Execution</label><select id="providerMode"><option value="npu">Qualcomm NPU (strict)</option><option value="cpu">CPU</option></select></div></div>
<div class="layout">
<section class="card"><h3 id="stageTitle">YOLO11n · image or webcam</h3><div class="stage"><div id="emptyState">Upload a picture or start your camera to begin.</div><canvas id="outputCanvas"></canvas><video id="cameraVideo" autoplay playsinline></video></div>
<div class="controls"><input id="imageFile" class="file-input" type="file" accept="image/*"><label class="upload-button" for="imageFile">Add image</label><span id="fileName" class="file-name">No image selected</span><button class="primary" id="runButton">Run inference</button><button id="startButton">Start camera</button><button id="stopButton">Stop camera</button><button id="clearButton">Clear</button><button id="downloadButton">Download result</button></div><p class="subtle">Camera frames are processed locally by this app. NPU mode disables CPU EP fallback.</p><div id="status" class="status"></div></section>
<aside><section class="card"><h3>Current inference</h3><div class="metric-grid"><div class="metric"><span>Inference</span><strong id="metricTime">—</strong></div><div class="metric"><span>Live FPS</span><strong id="metricFps">—</strong></div><div class="metric"><span>Execution provider</span><strong id="metricProvider" style="font-size:15px">—</strong></div><div class="metric"><span>Objects / predictions</span><strong id="metricCount">—</strong></div></div><div id="results"><div class="result"><span>Waiting for inference</span><span>—</span></div></div></section>
<section class="card benchmark"><div class="benchmark-head"><div><h3 style="margin:0">CPU vs NPU benchmark</h3><p class="subtle" style="margin:4px 0 0">Warm-ups and repeated inference runs on the sample image.</p></div><button id="benchmarkButton">Run benchmark</button></div><div id="benchmarkResults"><p class="bench-empty">No measurements yet. Results will be measured on this device.</p></div><div class="footer">Model load time is captured at startup. Memory shows whole-app process RSS.</div></section></aside>
</div>
</main>
<script src="/static/vendor/lenis.min.js"></script>
<script>
if(!window.matchMedia("(prefers-reduced-motion: reduce)").matches){
  const lenis=new Lenis({duration:1.05,easing:t=>Math.min(1,1.001-Math.pow(2,-10*t)),smoothWheel:true});
  function raf(time){lenis.raf(time);requestAnimationFrame(raf)}
  requestAnimationFrame(raf);
}
const $=id=>document.getElementById(id);
const canvas=$("outputCanvas"),ctx=canvas.getContext("2d"),video=$("cameraVideo");
let cameraStream=null,cameraRunning=false,sourceImage=null,lastDetections=[],frameTimes=[];
const colorFor=()=>"#d71920";
function status(message,error=false){$("status").textContent=message;$("status").classList.toggle("error",error)}
function setMetrics(data,clientFps){$("metricTime").textContent=`${data.inference_ms} ms`;$("metricFps").textContent=clientFps?`${clientFps.toFixed(1)}`:`${data.fps||"—"}`;$("metricProvider").textContent=data.provider;$("metricCount").textContent=String(data.detections?data.detections.length:data.predictions.length)}
function drawResults(source,data){
  canvas.width=source.width;canvas.height=source.height;canvas.style.display="block";$("emptyState").style.display="none";ctx.drawImage(source,0,0,canvas.width,canvas.height);
  lastDetections=data.detections||[];const results=$("results");results.innerHTML="";
  if(data.task==="detection"){
    for(const d of lastDetections){const [x1,y1,x2,y2]=d.box;ctx.strokeStyle=colorFor(d.class_id);ctx.lineWidth=Math.max(2,canvas.width/400);ctx.strokeRect(x1,y1,x2-x1,y2-y1);const label=`${d.label} ${(d.confidence*100).toFixed(1)}%`;ctx.font=`${Math.max(13,canvas.width/60)}px Segoe UI`;const tw=ctx.measureText(label).width;ctx.fillStyle=colorFor(d.class_id);ctx.fillRect(x1,Math.max(0,y1-24),tw+12,24);ctx.fillStyle="#ffffff";ctx.fillText(label,x1+6,Math.max(17,y1-7));}
    if(!lastDetections.length)results.innerHTML='<div class="result"><span>No objects above confidence threshold</span><span>—</span></div>';
    else for(const d of lastDetections){const row=document.createElement("div");row.className="result";const name=document.createElement("span");name.textContent=d.label;const value=document.createElement("strong");value.textContent=`${(d.confidence*100).toFixed(1)}%`;row.append(name,value);results.append(row)}
  }else{
    lastDetections=[];for(const p of data.predictions){const row=document.createElement("div");row.className="result";const name=document.createElement("span");name.textContent=p.label;const value=document.createElement("strong");value.textContent=`${p.confidence}%`;row.append(name,value);results.append(row)}
  }
}
async function postImage(blob,source){
  const task=$("taskMode").value,mode=$("providerMode").value,form=new FormData();form.append("file",blob,"frame.jpg");
  const started=performance.now(),response=await fetch(`/api/${task==="detect"?"detect":"classify"}?mode=${mode}`,{method:"POST",body:form});
  const data=await response.json();if(!response.ok)throw new Error(data.detail||"Inference request failed");
  const now=performance.now();frameTimes.push(now);frameTimes=frameTimes.filter(t=>now-t<3000);const fps=frameTimes.length>1?(frameTimes.length-1)*1000/(frameTimes[frameTimes.length-1]-frameTimes[0]):null;
  setMetrics(data,fps);drawResults(source,data);return data
}
$("runButton").onclick=async()=>{
  const file=$("imageFile").files[0];if(!file){status("Choose an image first.",true);return}
  try{status("Running locally…");sourceImage=await createImageBitmap(file);await postImage(file,sourceImage);status("Inference complete.")}catch(e){status(e.message,true)}
};
$("imageFile").onchange=()=>{const f=$("imageFile").files[0];$("fileName").textContent=f?f.name:"No image selected";if(!f)return;createImageBitmap(f).then(bitmap=>{sourceImage=bitmap;canvas.width=bitmap.width;canvas.height=bitmap.height;canvas.style.display="block";$("emptyState").style.display="none";ctx.drawImage(bitmap,0,0);status("Image ready. Press Run inference.")}).catch(e=>status(e.message,true))};
$("startButton").onclick=async()=>{
  if(!navigator.mediaDevices?.getUserMedia){status("Camera access requires localhost or HTTPS in a supported browser.",true);return}
  try{cameraStream=await navigator.mediaDevices.getUserMedia({video:{facingMode:"environment"},audio:false});video.srcObject=cameraStream;await video.play();cameraRunning=true;status("Camera running. Processing one frame at a time.");cameraLoop()}catch(e){status(`Cannot start camera: ${e.message}`,true)}
};
async function cameraLoop(){if(!cameraRunning)return;if(video.readyState>=2){const frame=document.createElement("canvas");frame.width=video.videoWidth;frame.height=video.videoHeight;frame.getContext("2d").drawImage(video,0,0);try{const blob=await new Promise(resolve=>frame.toBlob(resolve,"image/jpeg",.86));if(blob)await postImage(blob,frame)}catch(e){status(e.message,true);stopCamera();return}}if(cameraRunning)setTimeout(cameraLoop,20)}
function stopCamera(){cameraRunning=false;if(cameraStream){cameraStream.getTracks().forEach(track=>track.stop());cameraStream=null}video.srcObject=null}
$("stopButton").onclick=()=>{stopCamera();status("Camera stopped.")};
$("clearButton").onclick=()=>{stopCamera();ctx.clearRect(0,0,canvas.width,canvas.height);canvas.width=0;canvas.height=0;canvas.style.display="none";$("emptyState").style.display="block";$("imageFile").value="";$("fileName").textContent="No image selected";lastDetections=[];frameTimes=[];$("results").innerHTML='<div class="result"><span>Waiting for inference</span><span>—</span></div>';for(const id of ["metricTime","metricFps","metricProvider","metricCount"])$(id).textContent="—";status("Cleared.")};
$("downloadButton").onclick=()=>{if(!canvas.width){status("There is no result image to download.",true);return}const a=document.createElement("a");a.href=canvas.toDataURL("image/png");a.download="npu-ai-lab-result.png";a.click()};
$("taskMode").onchange=()=>{const detecting=$("taskMode").value==="detect";$("stageTitle").textContent=detecting?"YOLO11n · image or webcam":"MobileNetV2 · image classification";$("startButton").disabled=!detecting;if(!detecting&&cameraRunning){stopCamera();status("Camera stopped because webcam detection is available only in YOLO mode.")}};
$("benchmarkButton").onclick=async()=>{const button=$("benchmarkButton");button.disabled=true;button.textContent="Measuring…";$("benchmarkResults").innerHTML='<p class="bench-empty">Running warm-ups and repeated measurements. YOLO CPU runs may take several seconds.</p>';try{const r=await fetch("/api/benchmark",{method:"POST"}),data=await r.json();if(!r.ok)throw new Error(data.detail||"Benchmark failed");let html=`<table class="bench-table"><thead><tr><th>Model / mode</th><th>Avg ms</th><th>FPS</th><th>Load ms</th></tr></thead><tbody>`;for(const [model,v] of Object.entries(data.models)){for(const mode of ["cpu","npu"]){const d=v[mode];html+=`<tr><td>${model} · ${mode.toUpperCase()}</td><td>${d.average_ms}</td><td>${d.fps}</td><td>${v[mode+"_load_ms"]}</td></tr>`}}html+=`</tbody></table><p class="bench-empty">${data.settings.warmups} warm-ups, ${data.settings.runs} measured runs. Aggregate app RSS: ${data.process_rss_mb} MB.</p>`;$("benchmarkResults").innerHTML=html}catch(e){$("benchmarkResults").textContent=e.message}finally{button.disabled=false;button.textContent="Run benchmark"}};
fetch("/api/health").then(r=>r.json()).then(h=>{$("healthPill").textContent=h.status==="ready"&&h.cpu_fallback_disabled_for_npu?"QNN NPU verified · strict fallback disabled":"NPU status unavailable"}).catch(()=>{$("healthPill").textContent="NPU status unavailable"});
</script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)
