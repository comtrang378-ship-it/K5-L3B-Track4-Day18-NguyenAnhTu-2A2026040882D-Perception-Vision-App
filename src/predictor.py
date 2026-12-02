from __future__ import annotations

from pathlib import Path
from typing import TypedDict

import torch
from PIL import Image
from torchvision import models, transforms


class Prediction(TypedDict):
    label: str
    confidence: float


class ImageClassifier:
    def __init__(self, checkpoint_path: Path, device: torch.device | None = None):
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if not isinstance(checkpoint, dict):
            raise ValueError("Checkpoint must contain a dictionary.")

        class_names = checkpoint.get("class_names")
        if (
            not isinstance(class_names, list)
            or not class_names
            or not all(isinstance(name, str) for name in class_names)
            or len(set(class_names)) != len(class_names)
        ):
            raise ValueError("Checkpoint contains invalid class_names.")

        class_to_idx = checkpoint.get("class_to_idx")
        expected_mapping = {name: index for index, name in enumerate(class_names)}
        if class_to_idx != expected_mapping:
            raise ValueError("Checkpoint class_to_idx does not match class_names.")

        image_size = checkpoint.get("image_size")
        if not isinstance(image_size, int) or image_size < 1:
            raise ValueError("Checkpoint contains an invalid image_size.")

        state_dict = checkpoint.get("model_state_dict")
        if not isinstance(state_dict, dict):
            raise ValueError("Checkpoint does not contain model_state_dict.")

        self.class_names = class_names
        self.image_size = image_size
        self.epoch = checkpoint.get("epoch")
        self.validation_accuracy = checkpoint.get("val_accuracy")
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # The state dict matches EfficientNet-B0; checkpoint model_name metadata is stale.
        self.model = models.efficientnet_b0(weights=None, num_classes=len(class_names))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def predict(self, image: Image.Image, top_k: int = 3) -> list[Prediction]:
        if not 1 <= top_k <= len(self.class_names):
            raise ValueError(f"top_k must be between 1 and {len(self.class_names)}.")

        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            probabilities = torch.softmax(self.model(tensor), dim=1)[0]
            scores, indices = probabilities.topk(top_k)

        return [
            {"label": self.class_names[index], "confidence": float(score)}
            for score, index in zip(scores.cpu().tolist(), indices.cpu().tolist())
        ]
