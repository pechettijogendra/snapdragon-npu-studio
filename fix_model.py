
import onnx
from onnx.tools import update_model_dims

input_model = "models/mobilenetv2-12-qdq.onnx"
output_model = "models/mobilenetv2-fixed.onnx"

model = onnx.load(input_model)

model = update_model_dims.update_inputs_outputs_dims(
    model,
    {"input": [1, 3, 224, 224]},
    {"output": [1, 1000]}
)

onnx.save(model, output_model)

print("Model successfully converted!")
print("New model: models/mobilenetv2-fixed.onnx")
