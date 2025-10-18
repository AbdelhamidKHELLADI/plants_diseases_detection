import torch
from utils.model import create_mobile_net, get_data_loaders

# Load model
model = create_mobile_net(num_classes=38, device='cpu')
model.load_state_dict(torch.load("models/mobilenet_model.pth", map_location="cpu",weights_only=True))
model.eval()

# Prepare for quantization
model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
torch.quantization.prepare(model, inplace=True)
train_loader,*_=get_data_loaders("/media/data/plants_diseases_dataset")
# Calibration using a few batches
for images, _ in train_loader:  # small subset
    model(images)

# Convert to INT8
torch.quantization.convert(model, inplace=True)
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model,
    dummy_input,
    "models/mobilenet_model_pt_int8.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)
