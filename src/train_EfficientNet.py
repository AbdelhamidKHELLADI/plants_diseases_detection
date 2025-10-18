import os
import torch
import torch.nn as nn
import torch.optim as optim
from utils.model import get_data_loaders, create_efficientnet, train
import mlflow
import click

PATH="/media/data/plants_diseases_dataset"
if 'MLFLOW_EXPERIMENT_NAME' not in os.environ:
    mlflow.set_experiment("Plants_Diseases_Experiment")
@click.command()
@click.option('--batch_size', default=32, help='Batch size for training')
@click.option('--learning_rate', default=0.001, help='Learning rate for optimizer')
@click.option('--num_epochs', default=10, help='Number of epochs for training')
def main(batch_size, learning_rate, num_epochs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, valid_loader, num_classes, _ =get_data_loaders(path=PATH, batch_size=batch_size)
    model=create_efficientnet(num_classes,device=device)
    criterion=nn.CrossEntropyLoss()
    optimizer=optim.Adam(model.parameters(), lr=learning_rate)

    with mlflow.start_run(run_name="EfficientNet_Training"):
        trained_model=train(model, train_loader, valid_loader, criterion, optimizer, num_epochs, device)
        mlflow.pytorch.log_model(
            pytorch_model=trained_model,
            artifact_path="efficientnet",
            registered_model_name="efficientnet_model"
        )

    os.makedirs("models", exist_ok=True)
    torch.save(trained_model.state_dict(), "models/efficientnet_model.pth")

    
if __name__ == "__main__":
    main()