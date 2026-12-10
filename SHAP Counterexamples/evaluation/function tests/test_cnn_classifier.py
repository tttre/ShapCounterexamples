"""Display predictions from the saved CNN on random held-out test images."""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.Data.Utils.render_image import show_image
from src.Models.CNN.model import ShapeCNN
from src.Models.Utils.prediction import predict


def show_test_predictions(n_examples=5, seed=42):
    model = ShapeCNN()
    model_path = PROJECT_ROOT / "caches" / "model_cache" / "shape_cnn.pt"
    weights = torch.load(model_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights)

    data_path = PROJECT_ROOT / "caches" / "data_cache" / "image_test_dataset.npz"
    with np.load(data_path, allow_pickle=False) as data:
        labels = data["shape"]
        indices = np.random.default_rng(seed).choice(
            len(labels), size=min(n_examples, len(labels)), replace=False
        )
        images = data["images"][indices].astype(np.float32)
        labels = labels[indices]

    # The existing predict helper sets evaluation mode and disables gradients.
    logits = predict(model, images[:, None, :, :]).reshape(-1)
    probabilities = torch.sigmoid(torch.as_tensor(logits)).numpy()
    predictions = (logits >= 0).astype(int)
    names = ("circle", "square")

    for index, image, label, prediction, probability in zip(
        indices, images, labels, predictions, probabilities
    ):
        title = (
            f"Test #{index} | True: {names[int(label)]} | "
            f"Predicted: {names[int(prediction)]}\n"
            f"P(square) = {probability:.1%}"
        )
        print(title.replace("\n", " | "), flush=True)
        figure = plt.figure(figsize=(5, 5))
        plt.title(title)
        show_image(image)
        plt.close(figure)


if __name__ == "__main__":
    show_test_predictions()
