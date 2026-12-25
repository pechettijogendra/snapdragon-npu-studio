import numpy as np
from pathlib import Path
from PIL import Image, ImageOps

from onnxruntime.quantization import (
    CalibrationDataReader,
    QuantType,
    quantize
)

from onnxruntime.quantization.execution_providers.qnn import (
    get_qnn_qdq_config,
    qnn_preprocess_model
)

class YoloDataReader(CalibrationDataReader):

    def __init__(self):
        folder = Path("calibration_images")

        self.images = sorted(
            p for p in folder.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

        if not self.images:
            raise ValueError("No calibration images found!")

        self.index = 0
        print("Calibration images:", len(self.images))

    def get_next(self):
        if self.index >= len(self.images):
            return None

        path = self.images[self.index]
        self.index += 1

        image = Image.open(path).convert("RGB")

        image = ImageOps.pad(
            image, (640, 640),
            color=(114, 114, 114)
        )

        image = np.asarray(image, dtype=np.float32)
        image = image.transpose(2, 0, 1)
        image = np.expand_dims(image, axis=0) / 255.0

        print(f"Processing {self.index}/{len(self.images)}")

        return {"images": image}

    def rewind(self):
        self.index = 0


if __name__ == "__main__":

    original = "models/yolo11n.onnx"
    preprocessed = "models/yolo11n.preproc.onnx"
    output = "models/yolo11n.qdq.onnx"

    print("Preparing model...")

    changed = qnn_preprocess_model(
        original, preprocessed
    )

    model_path = preprocessed if changed else original

    reader = YoloDataReader()

    print("Creating QNN quantization configuration...")

    config = get_qnn_qdq_config(
        model_path,
        reader,
        activation_type=QuantType.QUInt16,
        weight_type=QuantType.QUInt8
    )

    print("Quantizing model...")

    quantize(model_path, output, config)

    print("Quantization completed!")
    print("Saved:", output)