import onnxruntime as ort
import numpy as np
from PIL import Image
import os

# -------------------------
# 1. Load categories
# -------------------------
data_dir = "/media/data/plants_diseases_dataset/train"
categories = sorted(os.listdir(data_dir))
print(f"Classes ({len(categories)}): {categories}")

# -------------------------
# 2. Load ONNX model
# -------------------------
onnx_model_path = "models/mobilenet_model_int8.onnx"
session = ort.InferenceSession(onnx_model_path, providers=["CPUExecutionProvider"])
onnx_model_path_f32="models/mobilenet_model.onnx"
session_f32 = ort.InferenceSession(onnx_model_path_f32, providers=["CPUExecutionProvider"])
# -------------------------
# 3. Preprocessing function
# -------------------------
def preprocess_image(image_path):
    """Prepares an image for ONNX inference."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize((224, 224))  


    img = np.array(img).astype(np.float32) / 255.0


    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    img = (img - mean) / std


    img = np.transpose(img, (2, 0, 1))
    img = np.expand_dims(img, axis=0)

    return img.astype(np.float32)

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def run_sample(session, image_path, categories):
    """Run inference on a single image and print top-5 predictions."""
    img_input = preprocess_image(image_path)

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    preds = session.run([output_name], {input_name: img_input})[0]
    preds = preds.flatten()
    probs = softmax(preds)


    top5_idx = np.argsort(-probs)[:5]
    top5_labels = [categories[i] for i in top5_idx]
    top5_probs = probs[top5_idx]


    pred_idx = top5_idx[0]
    pred_label = top5_labels[0]

    print(f"\n🖼️ Image: {os.path.basename(image_path)}")
    print(f"🔹 Predicted: {pred_label} ({pred_idx})\n")
    print("🏆 Top 5 Predictions:")
    for i, (lbl, prob) in enumerate(zip(top5_labels, top5_probs), 1):
        print(f"  {i}. {lbl:35s} → {prob*100:.2f}%")

    return pred_label


sample_image = "/media/data/plants_diseases_dataset/train/Apple___Black_rot/0ebea6f4-08e4-4380-86f8-34d854697e32___JR_FrgE.S 2877.JPG"
if os.path.exists(sample_image):
    print('thinking..............................................')
    run_sample(session, sample_image, categories)
    run_sample(session_f32, sample_image, categories)
else:
    print("⚠️ Sample image not found. Please update 'sample_image' path.")
