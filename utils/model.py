import os
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix
import numpy as np
from PIL import Image
import mlflow



def get_data_loaders(path,batch_size=32):
    transform=transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_dataset=datasets.ImageFolder(os.path.join(path, 'train'), transform=transform)
    valid_dataset=datasets.ImageFolder(os.path.join(path, 'valid'), transform=transform)
    train_loader= DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True,pin_memory=True, num_workers=4)
    valid_loader= DataLoader(dataset=valid_dataset, batch_size=batch_size, shuffle=False,pin_memory=True, num_workers=4)
    num_classes=len(train_dataset.classes)
    class_names=train_dataset.classes
    return train_loader, valid_loader, num_classes, class_names

def create_efficientnet(num_classes,device):
    model=models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
    num_ftrs=model.classifier[1].in_features
    model.classifier[1]=nn.Linear(num_ftrs, num_classes)
    return model.to(device)


def create_mobile_net(num_classes,device):
    model=models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    num_ftrs=model.classifier[3].in_features
    model.classifier[3]=nn.Linear(num_ftrs, num_classes)

    return model.to(device)


def train(model, train_loader, valid_loader, criterion, optimizer, num_epochs, device):
    mlflow.log_params({
        "optimizer": optimizer.__class__.__name__,
        "learning_rate": optimizer.param_groups[0]['lr'],
        "num_epochs": num_epochs,
        "batch_size": train_loader.batch_size,
        "model_architecture": model.__class__.__name__
    })
    for epoch in range(num_epochs):
        model.train()
        running_loss=0.0
        correct=0
        total=0
        for images, labels in train_loader:
            images, labels=images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs=model(images)
            loss=criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss+=loss.item()*images.size(0)
            _, predicted=torch.max(outputs.data, 1)
            total+=labels.size(0)
            correct+=(predicted==labels).sum().item()
        epoch_loss=running_loss/len(train_loader.dataset)
        epoch_acc=100*correct/total
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")
        val_loss,val_acc,_=validate(model, valid_loader, criterion, device)
        mlflow.log_metrics({
            "train_loss": epoch_loss,
            "train_accuracy": epoch_acc,
            "validation_loss": val_loss,
            "validation_accuracy": val_acc
        }, step=epoch)

    return model
    
def validate(model, valid_loader, criterion, device):
    model.eval()
    running_loss=0.0
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels=images.to(device), labels.to(device)
            outputs=model(images)
            loss=criterion(outputs, labels)
            running_loss+=loss.item()*images.size(0)
            _, predicted=torch.max(outputs.data, 1)
            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(predicted.cpu().numpy())
  
        epoch_loss=running_loss/len(valid_loader.dataset)

        all_labels = np.array(all_labels)
        all_preds = np.array(all_preds)
        accuracy = 100 * np.sum(all_preds == all_labels) / len(all_labels)

        print(f"Validation Loss: {epoch_loss:.4f}, Validation Accuracy: {accuracy:.2f}%")
        cm = confusion_matrix(all_labels, all_preds)
        return epoch_loss, accuracy, cm

test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  
            std=[0.229, 0.224, 0.225]
        )
])


def test_image(model, image, device, true_label_name, class_names):
    model.eval()
    image = image.to(device).unsqueeze(0)  
    output = model(image)
    _, predicted = torch.max(output.data, 1)
    predicted_label = class_names[predicted.item()]
    #print(f"True Label: {true_label_name}, Predicted Label: {predicted_label}")

def test_dir(test_path, model, device, class_names):


    for img_name in os.listdir(test_path):
        if not img_name.lower().endswith(('.jpg', '.png', '.jpeg')):
            continue  # skip non-image files

        true_label = img_name.split('.')[0]
        true_label_name = ''.join([c for c in true_label if not c.isdigit()])

        img_path = os.path.join(test_path, img_name)
        image = Image.open(img_path).convert("RGB")
        image = test_transform(image)

        test_image(model, image, device, true_label_name, class_names)
    
def get_metrics_per_class(confusion_matrix,class_names):
    num_classes = confusion_matrix.shape[0]
    metrics = {}
    for i in range(num_classes):
        TP = confusion_matrix[i, i]
        FP = confusion_matrix[:, i].sum() - TP
        FN = confusion_matrix[i, :].sum() - TP
        TN = confusion_matrix.sum() - (TP + FP + FN)

        accuracy = (TP + TN) / confusion_matrix.sum() if confusion_matrix.sum() > 0 else 0
        precision = TP / (TP + FP) if (TP + FP) > 0 else 0
        recall = TP / (TP + FN) if (TP + FN) > 0 else 0
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

        metrics[class_names[i]] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1-score': f1_score
        }
    return metrics