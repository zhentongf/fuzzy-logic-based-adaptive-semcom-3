"""Train an SVHN image classifier used to score communication reconstructions."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import get_device, set_seed


class SVHNClassifier(nn.Module):
    """Small convolutional classifier for 32x32 RGB SVHN images."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.25), nn.Linear(128, 10))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


def train_classifier(
    data_root: str | Path = "data",
    checkpoint: str | Path = "outputs/checkpoints/classifier_svhn.pt",
    log_dir: str | Path = "outputs/train_classifier_svhn",
    epochs: int = 20,
    batch_size: int = 128,
    learning_rate: float = 0.001,
    num_workers: int = 0,
    seed: int = 2026,
    device_name: str = "auto",
) -> Path:
    if epochs <= 0 or batch_size <= 0 or learning_rate <= 0:
        raise ValueError("epochs, batch_size, and learning_rate must be positive.")
    set_seed(seed)
    device = get_device(device_name)
    dataset = datasets.SVHN(
        str(data_root), split="train", download=True,
        transform=transforms.ToTensor(),
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model = SVHNClassifier().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()

    log_path_dir = Path(log_dir)
    log_path_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_path_dir / f"train_log_{timestamp}.csv"
    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "train_accuracy"])
        for epoch in range(1, epochs + 1):
            model.train()
            loss_sum = 0.0
            correct = 0
            total = 0
            for images, labels in loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True).long()
                logits = model(images)
                loss = criterion(logits, labels)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                count = labels.size(0)
                loss_sum += loss.item() * count
                correct += (logits.argmax(dim=1) == labels).sum().item()
                total += count
            epoch_loss = loss_sum / total
            epoch_accuracy = correct / total
            writer.writerow([epoch, f"{epoch_loss:.8f}", f"{epoch_accuracy:.8f}"])
            log_file.flush()
            print(f"Epoch {epoch:03d}/{epochs} | loss={epoch_loss:.5f} | accuracy={epoch_accuracy:.4%}")

    checkpoint_path = Path(checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "model_name": "SVHNClassifier",
        "num_classes": 10,
        "input_range": [0.0, 1.0],
        "epochs": epochs,
        "training_accuracy": epoch_accuracy,
        "seed": seed,
    }, checkpoint_path)
    print(f"Saved classifier checkpoint: {checkpoint_path}")
    print(f"Saved classifier training log: {log_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--checkpoint", default="outputs/checkpoints/classifier_svhn.pt")
    parser.add_argument("--log-dir", default="outputs/train_classifier_svhn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda")
    args = parser.parse_args()
    train_classifier(
        data_root=args.data_root,
        checkpoint=args.checkpoint,
        log_dir=args.log_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        seed=args.seed,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
