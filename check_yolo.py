import onnx
from onnx import TensorProto

model = onnx.load("models/yolo11n.onnx")

print("===== MODEL DATA TYPES =====")

for item in model.graph.input:
    dtype = item.type.tensor_type.elem_type
    print("Input:", item.name, TensorProto.DataType.Name(dtype))

for item in model.graph.output:
    dtype = item.type.tensor_type.elem_type
    print("Output:", item.name, TensorProto.DataType.Name(dtype))

print("===== WEIGHT DATA TYPES =====")

types = set()

for weight in model.graph.initializer:
    types.add(TensorProto.DataType.Name(weight.data_type))

print("Weights:", types)