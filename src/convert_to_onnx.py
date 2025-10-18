import os
import torch
import onnx
import numpy as np
from PIL import Image
from torchvision import transforms
from onnxruntime.quantization import (
    
    quantize_dynamic,
    QuantType,
    CalibrationDataReader,
    CalibrationMethod
)
from utils.model import create_efficientnet, create_mobile_net

from onnxruntime.quantization.quantize import quantize_static


class PlantCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader for ONNX static INT8 quantization."""

    def __init__(self, dataset_dir, input_name, num_samples=500):
        self.input_name = input_name
        self.image_paths = []

        # Collect sample images from dataset
        for cls in os.listdir(dataset_dir):
            cls_path = os.path.join(dataset_dir, cls)
            if not os.path.isdir(cls_path):
                continue
            imgs = [
                os.path.join(cls_path, i)
                for i in os.listdir(cls_path)
                if i.lower().endswith((".jpg", ".png", ".jpeg"))
            ]
            self.image_paths.extend(imgs[:20])
            if len(self.image_paths) >= num_samples:
                break

        self.image_paths = self.image_paths[:num_samples]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
        self.preprocess_index = 0

    def get_next(self):
        if self.preprocess_index < len(self.image_paths):
            img_path = self.image_paths[self.preprocess_index]
            self.preprocess_index += 1

            img = Image.open(img_path).convert("RGB")
            img = self.transform(img).unsqueeze(0).numpy().astype(np.float32)
            return {self.input_name: img}
        else:
            return None


def load_model(model_path, num_classes, device):
    print(f"Loading model from {model_path}...")
    if "mobilenet" in model_path.lower():
        model = create_mobile_net(num_classes=num_classes, device=device)
    else:
        model = create_efficientnet(num_classes=num_classes, device=device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print("✅ Model loaded successfully.")
    return model


def export_to_onnx(model, onnx_path, device):
    dummy_input = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    )
    print(f"✅ Exported to ONNX: {onnx_path}")


def quantize_onnx_static(onnx_path, quantized_path, cal_dataset_dir):
    print("⚙️ Starting static INT8 quantization (Entropy calibration)...")
    model = onnx.load(onnx_path)
    input_name = model.graph.input[0].name
    dr = PlantCalibrationDataReader(cal_dataset_dir, input_name, num_samples=500)

    quantize_static(
        model_input=onnx_path,
        model_output=quantized_path,
        calibration_data_reader=dr,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8,
        per_channel=True,
        reduce_range=False,
        calibration_method=CalibrationMethod.Entropy  # ✅ Use entropy for better accuracy
    )

    print(f"✅ Static quantized model saved to {quantized_path}")


def quantize_onnx_dynamic(onnx_path, quantized_path):
    print("⚙️ Starting dynamic INT8 quantization (weights only)...")
    quantize_dynamic(
        model_input=onnx_path,
        model_output=quantized_path,
        weight_type=QuantType.QInt8,
        per_channel=True
    )
    print(f"✅ Dynamic quantized model saved to {quantized_path}")


def compare_sizes(pth_path, onnx_path, static_quantized_path, dynamic_quantized_path):
    def size_mb(path):
        return os.path.getsize(path) / (1024 * 1024) if os.path.exists(path) else 0.0

    print("\n📊 Model Size Comparison:")
    print(f"PyTorch (.pth):                {size_mb(pth_path):.2f} MB")
    print(f"ONNX FP32 (.onnx):             {size_mb(onnx_path):.2f} MB")
    print(f"ONNX INT8 Static (quantized):  {size_mb(static_quantized_path):.2f} MB")
    print(f"ONNX INT8 Dynamic (quantized): {size_mb(dynamic_quantized_path):.2f} MB")
    if os.path.exists(onnx_path) and os.path.exists(static_quantized_path):
        print(f"💾 Static size reduction:  {100 * (1 - size_mb(static_quantized_path)/size_mb(onnx_path)):.2f}%")
    if os.path.exists(onnx_path) and os.path.exists(dynamic_quantized_path):
        print(f"💾 Dynamic size reduction: {100 * (1 - size_mb(dynamic_quantized_path)/size_mb(onnx_path)):.2f}%")


def main():
    MODEL_PATH = "models/mobilenet_model.pth"
    ONNX_PATH = "models/mobilenet_model.onnx"
    QUANTIZED_PATH = "models/mobilenet_model_int8.onnx"
    QUANTIZED_DYNAMIC_PATH = "models/mobilenet_model_dynamic_int8.onnx"
    NUM_CLASSES = 38
    CALIBRATION_DIR = "/media/data/plants_diseases_dataset/train"

    device = torch.device("cpu")

    # Load PyTorch model
    model = load_model(MODEL_PATH, NUM_CLASSES, device)

    # Export to ONNX
    export_to_onnx(model, ONNX_PATH, device)

    # Static INT8 quantization (with calibration)
    quantize_onnx_static(ONNX_PATH, QUANTIZED_PATH, CALIBRATION_DIR)

    # Dynamic INT8 quantization (weights only)
    quantize_onnx_dynamic(ONNX_PATH, QUANTIZED_DYNAMIC_PATH)

    # Compare file sizes
    compare_sizes(MODEL_PATH, ONNX_PATH, QUANTIZED_PATH, QUANTIZED_DYNAMIC_PATH)


if __name__ == "__main__":
    main()
