import os
import numpy as np
import onnxruntime
from PIL import Image
from tqdm import tqdm
import time

def preprocess_image(img_path):
    """Load and preprocess image for MobileNet/EfficientNet input."""
    img = Image.open(img_path).convert('RGB').resize((224, 224))
    img = np.asarray(img, dtype=np.float32) / 255.0
    img = (img - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    img = np.transpose(img, (2, 0, 1))  # HWC → CHW
    img = np.expand_dims(img, axis=0)   # Add batch dim
    return img.astype(np.float32)


def evaluate_model(session, categories, test_dir):
    """Evaluate one ONNX model."""
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    correct, total = 0, 0
    total_time = 0.0

    for label in tqdm(categories, desc="Evaluating"):
        class_dir = os.path.join(test_dir, label)
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            img = preprocess_image(img_path)

            start_time = time.time()
            preds = session.run([output_name], {input_name: img})[0]
            total_time += time.time() - start_time

            pred_idx = np.argmax(preds)
            if categories[pred_idx] == label:
                correct += 1
            total += 1

    acc = 100.0 * correct / total
    avg_time = (total_time / total) * 1000  
    return acc, avg_time


def safe_create_session(model_path):
    try:
        return onnxruntime.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"⚠️ Cannot create session for {model_path}: {e}")
        return None
    
def evaluate_onnx_models(fp32_model_path, int8_model_path, int8_dynamic_model, test_dir):
    categories = sorted(os.listdir(test_dir))
    print(f"🔹 Found {len(categories)} classes in: {test_dir}\n")

    print("📦 Loading FP32 model...")
    sess_fp32 = safe_create_session(fp32_model_path)

    print("📦 Loading INT8 model...")
    sess_int8 = safe_create_session(int8_model_path)

    print("📦 Loading Dynamic INT8 model...")
    sess_dynamic_int8 = safe_create_session(int8_dynamic_model)

    results = {}

    if sess_fp32:
        print("\n🚀 Evaluating FP32 model...")
        acc_fp32, time_fp32 = evaluate_model(sess_fp32, categories, test_dir)
        results["fp32"] = (acc_fp32, time_fp32)

    if sess_int8:
        print("\n⚡ Evaluating INT8 model...")
        acc_int8, time_int8 = evaluate_model(sess_int8, categories, test_dir)
        results["int8"] = (acc_int8, time_int8)

    if sess_dynamic_int8:
        print("\n⚡ Evaluating Dynamic INT8 model...")
        acc_dyn, time_dyn = evaluate_model(sess_dynamic_int8, categories, test_dir)
        results["int8_dynamic"] = (acc_dyn, time_dyn)

    print("\n📊 Results Summary:")
    if "fp32" in results:
        print(f"FP32   -> Acc: {results['fp32'][0]:.2f}% | Avg: {results['fp32'][1]:.2f} ms/img")
    if "int8" in results:
        print(f"STATIC -> Acc: {results['int8'][0]:.2f}% | Avg: {results['int8'][1]:.2f} ms/img")
    if "int8_dynamic" in results:
        print(f"DYNAMIC -> Acc: {results['int8_dynamic'][0]:.2f}% | Avg: {results['int8_dynamic'][1]:.2f} ms/img")

    if "fp32" in results and "int8" in results:
        print(f"\n⚙️ Speedup static: {results['fp32'][1] / results['int8'][1]:.2f}x faster")
    if "fp32" in results and "int8_dynamic" in results:
        print(f"⚙️ Speedup dynamic: {results['fp32'][1] / results['int8_dynamic'][1]:.2f}x faster")

    return results



if __name__ == "__main__":
    test_dir = "/media/data/plants_diseases_dataset/valid"
    fp32_model = "models/mobilenet_model.onnx"
    int8_model = "models/mobilenet_model_int8.onnx"
    int8_dynamic_model = "models/mobilenet_model_dynamic_int8.onnx"
    
    results = evaluate_onnx_models(fp32_model, int8_model,int8_dynamic_model, test_dir)
