"""
Шаг 4. Обучение (дообучение) одной модели-классификатора кадров.

Запускается 5 раз -- один раз на каждую архитектуру. Это и есть
"обучение 5 архитектур", которое требует задание: мы берём 5 разных
предобученных на ImageNet моделей и дообучаем (fine-tuning) каждую на
наших кадрах действий.

Примеры запуска:
    python src/train.py --model resnet18
    python src/train.py --model mobilenetv3
    python src/train.py --model efficientnet_b0
    python src/train.py --model densenet121
    python src/train.py --model vit_tiny

По умолчанию 5 эпох -- этого достаточно для fine-tuning на небольшом
датасете и укладывается по времени в бесплатный Colab GPU.
"""

import argparse
import json
import time
from pathlib import Path

import timm
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from dataset import FrameDataset, get_classes

# человекочитаемое имя -> имя модели в библиотеке timm
MODEL_MAP = {
    "resnet18": "resnet18",
    "mobilenetv3": "mobilenetv3_small_100",
    "efficientnet_b0": "efficientnet_b0",
    "densenet121": "densenet121",
    "vit_tiny": "vit_tiny_patch16_224",
}

IMG_SIZE = 224
SPLITS_CSV = "data/splits.csv"
MODELS_DIR = Path("models")
RUNS_DIR = Path("runs")


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return train_tf, eval_tf


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=list(MODEL_MAP.keys()))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Устройство: {device}")

    classes, class_to_idx = get_classes(SPLITS_CSV)
    num_classes = len(classes)
    print(f"Классы ({num_classes}): {classes}")

    train_tf, eval_tf = get_transforms()
    train_ds = FrameDataset(SPLITS_CSV, "train", class_to_idx, train_tf)
    val_ds = FrameDataset(SPLITS_CSV, "val", class_to_idx, eval_tf)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    timm_name = MODEL_MAP[args.model]
    model = timm.create_model(timm_name, pretrained=True, num_classes=num_classes)
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    start_time = time.time()

    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for imgs, labels in tqdm(train_loader, desc=f"[{args.model}] epoch {epoch+1}/{args.epochs}"):
            imgs, labels = imgs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / len(train_ds)

        model.eval()
        val_loss, correct = 0.0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                correct += (outputs.argmax(1) == labels).sum().item()
        val_loss /= len(val_ds)
        val_acc = correct / len(val_ds)

        print(f"epoch {epoch+1}: train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

    train_time = time.time() - start_time

    MODELS_DIR.mkdir(exist_ok=True)
    ckpt_path = MODELS_DIR / f"{args.model}.pt"
    torch.save({
        "model_state": model.state_dict(),
        "timm_name": timm_name,
        "classes": classes,
    }, ckpt_path)

    model_size_mb = ckpt_path.stat().st_size / (1024 * 1024)

    RUNS_DIR.mkdir(exist_ok=True)
    log = {
        "model": args.model,
        "timm_name": timm_name,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "img_size": IMG_SIZE,
        "train_time_sec": train_time,
        "model_size_mb": model_size_mb,
        "history": history,
    }
    with open(RUNS_DIR / f"{args.model}_train_log.json", "w") as f:
        json.dump(log, f, indent=2, ensure_ascii=False)

    print(f"\nГотово. Модель сохранена: {ckpt_path} ({model_size_mb:.1f} MB)")
    print(f"Время обучения: {train_time/60:.1f} мин")


if __name__ == "__main__":
    main()
