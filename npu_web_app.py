
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from PIL import Image
from io import BytesIO
from pathlib import Path
import numpy as np
import onnxruntime as ort
import onnxruntime_qnn as qnn
import uvicorn

# -------------------------------
# 1. FILE PATHS
# -------------------------------

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "mobilenetv2-fixed.onnx"
LABEL_PATH = BASE_DIR / "imagenet_classes.txt"

# -------------------------------
# 2. LOAD QUALCOMM NPU
# -------------------------------

print("Loading Qualcomm NPU...")

ort.register_execution_provider_library(
    "QNNExecutionProvider",
    qnn.get_library_path()
)

npu_devices = [
    d for d in ort.get_ep_devices()
    if d.ep_name == "QNNExecutionProvider"
    and d.device.type == ort.OrtHardwareDeviceType.NPU
]

if not npu_devices:
    raise RuntimeError("Qualcomm NPU not found!")

options = ort.SessionOptions()

options.add_session_config_entry(
    "session.disable_cpu_ep_fallback", "1"
)

options.add_provider_for_devices(
    npu_devices,
    {"backend_path": qnn.get_qnn_htp_path()}
)

session = ort.InferenceSession(
    str(MODEL_PATH),
    sess_options=options
)

print("NPU model loaded!")
print("Providers:", session.get_providers())

# -------------------------------
# 3. LOAD IMAGENET LABELS
# -------------------------------

with open(LABEL_PATH, "r", encoding="utf-8") as f:
    labels = [line.strip() for line in f if line.strip()]

# -------------------------------
# 4. IMAGE CLASSIFICATION
# -------------------------------


def classify_image(image):

    image = image.convert("RGB")
    image = image.resize((224, 224))

    # Convert image to float32
    img = np.array(image).astype(np.float32) / 255.0

    # Normalize using float32
    mean = np.array(
        [0.485, 0.456, 0.406], dtype=np.float32
    )

    std = np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )

    img = (img - mean) / std

    # Convert HWC to NCHW
    img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Ensure final input is float32
    img = img.astype(np.float32)

    # NPU inference
    output = session.run(None, {"input": img})

    scores = output[0][0]

    exp_scores = np.exp(scores - np.max(scores))
    probabilities = exp_scores / np.sum(exp_scores)

    top5 = np.argsort(probabilities)[-5:][::-1]

    results = []

    for index in top5:
        results.append({
            "label": labels[index],
            "confidence": round(
                float(probabilities[index] * 100), 2
            )
        })

    return results



# -------------------------------
# 5. FASTAPI APPLICATION
# -------------------------------

app = FastAPI()


@app.get("/", response_class=HTMLResponse)
def home():

    return """
<!DOCTYPE html>
<html>
<head>
<title>Qualcomm NPU AI Vision</title>

<style>

* {
    box-sizing: border-box;
}

body {
    margin: 0;
    font-family: Arial, sans-serif;
    background: #101010;
    color: white;
}

header {
    padding: 22px;
    text-align: center;
    background: #191919;
    border-bottom: 1px solid #333;
}

header h1 {
    margin: 0;
    color: #76b900;
}

header p {
    color: #aaa;
}

.container {
    max-width: 1100px;
    margin: 30px auto;
    padding: 20px;
}

.grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 20px;
}

.card {
    background: #1b1b1b;
    border: 1px solid #333;
    border-radius: 12px;
    padding: 20px;
}

h2 {
    color: #76b900;
}

video, #preview {
    width: 100%;
    max-height: 350px;
    background: black;
    border-radius: 8px;
    object-fit: contain;
}

button, .upload {
    display: inline-block;
    padding: 12px 18px;
    margin-top: 12px;
    border: none;
    border-radius: 7px;
    background: #76b900;
    color: black;
    font-weight: bold;
    cursor: pointer;
}

button:hover, .upload:hover {
    background: #91d900;
}

input {
    margin-top: 15px;
    width: 100%;
}

.status {
    color: #76b900;
    margin-top: 12px;
}

.result {
    margin: 18px 0;
}

.result-title {
    display: flex;
    justify-content: space-between;
    margin-bottom: 7px;
}

.bar-bg {
    width: 100%;
    height: 12px;
    background: #333;
    border-radius: 10px;
    overflow: hidden;
}

.bar {
    height: 100%;
    background: #76b900;
    width: 0%;
    border-radius: 10px;
    transition: width 0.4s ease;
}

#results {
    margin-top: 20px;
}

@media(max-width: 750px) {
    .grid {
        grid-template-columns: 1fr;
    }
}

</style>
</head>

<body>

<header>
    <h1>QUALCOMM NPU AI VISION</h1>
    <p>Real-time image recognition using Snapdragon NPU</p>
</header>

<div class="container">

<div class="grid">

    <div class="card">

        <h2>Live Webcam</h2>

        <video id="video" autoplay playsinline></video>

        <button onclick="startCamera()">Start Camera</button>
        <button onclick="stopCamera()">Stop Camera</button>

        <p class="status" id="cameraStatus">
            Camera is not running
        </p>

    </div>


    <div class="card">

        <h2>Upload Image</h2>

        <input
            type="file"
            id="fileInput"
            accept="image/*"
        >

        <img id="preview" style="display:none">

        <button onclick="uploadImage()">
            Classify Image
        </button>

        <p class="status" id="uploadStatus"></p>

    </div>

</div>


<div class="card" style="margin-top:20px">

    <h2>Top 5 Predictions</h2>

    <div id="results">
        <p>Waiting for an image...</p>
    </div>

</div>

</div>


<script>

const video = document.getElementById("video");

let cameraStream = null;
let cameraTimer = null;
let isProcessing = false;


// Display predictions


function showResults(data) {

    const results = document.getElementById("results");

    results.innerHTML = "";

    // Check backend response
    if (!data || !Array.isArray(data.predictions)) {

        results.textContent =
            "Classification error: " +
            (data?.error || "No predictions received");

        console.error("Backend response:", data);

        return;
    }

    data.predictions.forEach((item, index) => {

        const div = document.createElement("div");
        div.className = "result";

        const title = document.createElement("div");
        title.className = "result-title";

        const name = document.createElement("span");
        name.textContent = (index + 1) + ". " + item.label;

        const percent = document.createElement("strong");
        percent.textContent = item.confidence + "%";

        title.appendChild(name);
        title.appendChild(percent);

        const bg = document.createElement("div");
        bg.className = "bar-bg";

        const bar = document.createElement("div");
        bar.className = "bar";
        bar.style.width = item.confidence + "%";

        bg.appendChild(bar);

        div.appendChild(title);
        div.appendChild(bg);

        results.appendChild(div);
    });
}



// Send image to NPU

async function sendImage(blob) {

    const formData = new FormData();
    formData.append("file", blob, "image.jpg");

    const response = await fetch("/predict", {
        method: "POST",
        body: formData
    });

    const result = await response.text();

    if (!response.ok) {
        console.error("Backend error:", result);
        throw new Error(result);
    }

    const data = JSON.parse(result);
    showResults(data);
}


// Start webcam

async function startCamera() {

    try {

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: true
        });

        video.srcObject = cameraStream;

        document.getElementById("cameraStatus").textContent =
            "Camera running - NPU recognition active";

        if (cameraTimer) {
            clearInterval(cameraTimer);
        }

        cameraTimer = setInterval(async () => {

            if (isProcessing || video.readyState < 2) {
                return;
            }

            isProcessing = true;

            try {

                const canvas = document.createElement("canvas");

                canvas.width = video.videoWidth;
                canvas.height = video.videoHeight;

                const context = canvas.getContext("2d");

                context.drawImage(video, 0, 0);

                const blob = await new Promise(resolve => {
                    canvas.toBlob(resolve, "image/jpeg", 0.85);
                });

                if (blob) {
                    await sendImage(blob);
                }

            } catch (error) {

                console.error(error);

            } finally {

                isProcessing = false;

            }

        }, 1500);

    } catch (error) {

        alert("Cannot access webcam: " + error.message);

    }

}


// Stop webcam

function stopCamera() {

    if (cameraTimer) {
        clearInterval(cameraTimer);
        cameraTimer = null;
    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => track.stop());

        cameraStream = null;

    }

    video.srcObject = null;

    document.getElementById("cameraStatus").textContent =
        "Camera stopped";

}


// Image upload preview

document.getElementById("fileInput").addEventListener(
    "change",
    function() {

        const file = this.files[0];

        if (file) {

            const preview = document.getElementById("preview");

            preview.src = URL.createObjectURL(file);

            preview.style.display = "block";

        }

    }
);


// Upload and classify

async function uploadImage() {

    const file = document.getElementById("fileInput").files[0];

    if (!file) {
        alert("Please select an image first!");
        return;
    }

    try {

        document.getElementById("uploadStatus").textContent =
            "Classifying on Qualcomm NPU...";

        await sendImage(file);

        document.getElementById("uploadStatus").textContent =
            "Classification completed!";

    } catch (error) {

        document.getElementById("uploadStatus").textContent =
            error.message;

    }

}

</script>

</body>
</html>
"""


# -------------------------------
# 6. PREDICTION API
# -------------------------------


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    try:
        print("\n========== NEW IMAGE REQUEST ==========")

        contents = await file.read()

        print("Image received:", len(contents), "bytes")

        image = Image.open(BytesIO(contents)).convert("RGB")

        print("Image opened:", image.size)

        predictions = classify_image(image)

        print("Predictions:", predictions)

        return {
            "predictions": predictions
        }

    except Exception as e:
        import traceback

        traceback.print_exc()

        return {
            "error": str(e)
        }


# -------------------------------
# 7. START SERVER
# -------------------------------

if __name__ == "__main__":

    print("Starting NPU AI Vision application...")

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000
    )
