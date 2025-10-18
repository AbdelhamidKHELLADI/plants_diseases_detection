import os
import torch
import torch.nn as nn
from utils.model import get_data_loaders, create_mobile_net, validate, get_metrics_per_class
import seaborn as sns
import matplotlib.pyplot as plt
import pandas
import click

PATH="/media/data/plants_diseases_dataset"

@click.command()
@click.option('--model_path', default="models/mobilenet_model.pth", help='Path to the trained model')
def main(model_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, valid_loader, num_classes,class_names=get_data_loaders(path=PATH, batch_size=32)
    model=create_mobile_net(num_classes,device=device)
    model.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    criterion=nn.CrossEntropyLoss()
    _, val_accuracy, cm=validate(model, valid_loader, criterion, device)
    print(f"Validation Accuracy: {val_accuracy:.2f}%")
    print("Confusion Matrix:")
    print(cm)
    per_class_metrics=get_metrics_per_class(cm, class_names)
    df=pandas.DataFrame.from_dict(per_class_metrics, orient='index')
    plt.figure(figsize=(14, 8))
    sns.barplot(x=df.index, y='f1-score', data=df)
    plt.xticks(rotation=90)
    plt.title("F1-Score per Class")
    plt.xlabel("Class")
    plt.ylabel("F1-Score")
    plt.tight_layout()
    plt.savefig("etc/f1_score_per_class.png")

    plt.figure(figsize=(14, 8))
    sns.barplot(x=df.index, y='accuracy', data=df)
    plt.xticks(rotation=90)
    plt.title("Accuracy per Class")
    plt.xlabel("Class")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig("etc/accuracy_per_class.png")

    plt.figure(figsize=(14, 8))
    sns.barplot(x=df.index, y='recall', data=df)
    plt.xticks(rotation=90)
    plt.title("Recall per Class")
    plt.xlabel("Class")
    plt.ylabel("Recall")
    plt.tight_layout()
    plt.savefig("etc/recall_per_class.png")

    plt.figure(figsize=(14, 8))
    

if __name__ == "__main__":
    main()