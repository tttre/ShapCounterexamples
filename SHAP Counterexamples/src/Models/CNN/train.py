import numpy as np
import torch
from torch import nn
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from pathlib import Path
import sys
import copy

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from src.Models.CNN.model import ShapeCNN

cache_dir  = PROJECT_ROOT / "caches" / "data_cache"
cache_dir.mkdir(parents=True, exist_ok=True)

model_cache = PROJECT_ROOT / "caches" / "model_cache"
model_cache.mkdir(parents=True, exist_ok=True)

def fetch_data():
    train_data = np.load(cache_dir / "image_train_dataset.npz")
    X = train_data["images"]
    y = train_data["shape"]
    X_train, X_val, y_train, y_val = train_test_split(X,y,test_size=0.2,stratify=y)

    return (X_train, y_train), (X_val, y_val)

def make_loader(images,labels,shuffle):
    X = torch.as_tensor(images, dtype=torch.float32).unsqueeze(1)  # Add channel dimension
    y = torch.as_tensor(labels, dtype=torch.float32).reshape(-1)

    dataset = TensorDataset(X, y)
    return DataLoader(dataset, batch_size=32, shuffle=shuffle)

def train_CNN(model, train_loader, val_loader, num_epochs=10, learning_rate=0.001):
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    best_val_loss = float("inf")
    best_weights = None

    for epoch in range(num_epochs):
        ### Train Step
        model.train()
        train_loss = 0.0

        for images, labels in train_loader:
            optimizer.zero_grad() # Clear previous gradients

            outputs = model(images).squeeze(-1)
            loss = criterion(outputs, labels)

            loss.backward() # Backpropagation
            optimizer.step()

            train_loss += loss.item() * len(labels)

        train_loss /= len(train_loader.dataset)
        
        ### val Step
        model.eval()
        val_loss = 0.0
        correct = 0
        with torch.no_grad():
            for images, labels in val_loader:
                outputs = model(images).squeeze(-1)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * len(labels)

                predictions = (outputs >= 0)
                correct += (predictions == labels.bool()).sum().item()

        val_loss /= len(val_loader.dataset)
        val_accuracy = correct / len(val_loader.dataset)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())

        print(
            f"Epoch {epoch + 1:02d} | "
            f"Train loss: {train_loss:.4f} | "
            f"val loss: {val_loss:.4f} | "
            f"val accuracy: {val_accuracy:.1%}"
        )

    ### Save best model weights$
    torch.save(best_weights, model_cache / "shape_cnn.pt")
    print(f"Best model weights saved to: {model_cache / 'shape_cnn.pt'}")

def main():
    (X_train, y_train), (X_val, y_val) = fetch_data()

    train_loader = make_loader(X_train, y_train, shuffle=True)
    val_loader = make_loader(X_val, y_val, shuffle=False)

    model = ShapeCNN()
    train_CNN(model, train_loader, val_loader, num_epochs=3, learning_rate=0.001)



if __name__ == "__main__":
    main()