import os
import torch
import torch.nn as nn
from utils.model import create_mobile_net, create_efficientnet,test_dir,get_data_loaders
import time


PATH="/media/data/plants_diseases_dataset"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _,_,class_names=get_data_loaders(path=PATH, batch_size=32)
    model_path="models/mobilenet_model.pth"
    model=create_mobile_net(num_classes=38,device=device)
    model.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    start=time.time()
    results=test_dir(PATH+"/test",model, device, class_names=class_names)
    end=time.time()
    print(f"Time taken for inference by mobileNEt on test set: {end-start:.2f} seconds")
    model_path="models/efficientnet_model.pth"
    model2=create_efficientnet(num_classes=38,device=device)
    model2.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    start=time.time()
    results=test_dir(PATH+"/test",model2, device, class_names=class_names)
    end=time.time()
    print(f"Time taken for inference by efficientNet on test set: {end-start:.2f} seconds")

    print("size comparaison")
    print(f"MobileNet model size: {os.path.getsize('models/mobilenet_model.pth') / (1024 * 1024):.2f} MB")
    print(f"EfficientNet model size: {os.path.getsize('models/efficientnet_model.pth') / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()