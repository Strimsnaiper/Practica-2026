"""
Шаг 5. Оценка обученной модели на test-выборке.

Считает метрики двумя способами:
  - по кадрам (frame-level) -- просто accuracy на отдельных картинках
  - по видео (video-level) -- усредняем предсказания всех кадров одного
    видео (soft voting), это и есть финальный ответ "какое действие на
    видео", именно так будет работать демо-приложение

Плюс: время инференса на одно видео, размер модели, confusion matrix.

Запуск:
    python src/evaluate.py --model resnet18
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, confusion_matrix,
)
from torchvision import transforms
from PIL import Image

SPLITS_CSV = "data/splits.csv"
MODELS_DIR = Path("models")
RUNS_DIR = Path("runs")
IMG_SIZE = 224

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model(model_name: str, device):
    ckpt = torch.load(MODELS_DIR / f"{model_name}.pt", map_location=device)
    model = timm.create_model(ckpt["timm_name"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt["classes"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes = load_model(args.model, device)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    df = pd.read_csv(SPLITS_CSV)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    # --- frame-level предсказания ---
    frame_preds, frame_labels, frame_probs = [], [], []
    per_video_probs = {}  # video_id -> список softmax-векторов

    t0 = time.time()
    with torch.no_grad():
        for _, row in test_df.iterrows():
            img = Image.open(row["frame_path"]).convert("RGB")
            x = eval_tf(img).unsqueeze(0).to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]

            pred = int(np.argmax(probs))
            label = class_to_idx[row["class"]]

            frame_preds.append(pred)
            frame_labels.append(label)
            frame_probs.append(probs)

            per_video_probs.setdefault(row["video_id"], {"probs": [], "label": label})
            per_video_probs[row["video_id"]]["probs"].append(probs)

    total_time = time.time() - t0
    n_videos = len(per_video_probs)
    time_per_video = total_time / max(n_videos, 1)

    # --- video-level: усредняем softmax по всем кадрам видео ---
    video_preds, video_labels = [], []
    for vid, d in per_video_probs.items():
        avg_probs = np.mean(d["probs"], axis=0)
        video_preds.append(int(np.argmax(avg_probs)))
        video_labels.append(d["label"])

    # --- метрики ---
    frame_acc = accuracy_score(frame_labels, frame_preds)
    video_acc = accuracy_score(video_labels, video_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        video_labels, video_preds, average="macro", zero_division=0
    )
    cm = confusion_matrix(video_labels, video_preds, labels=list(range(len(classes))))

    model_size_mb = (MODELS_DIR / f"{args.model}.pt").stat().st_size / (1024 * 1024)

    results = {
        "model": args.model,
        "frame_accuracy": frame_acc,
        "video_accuracy": video_acc,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "time_per_video_sec": time_per_video,
        "model_size_mb": model_size_mb,
        "n_test_videos": n_videos,
        "classes": classes,
        "confusion_matrix": cm.tolist(),
    }

    RUNS_DIR.mkdir(exist_ok=True)
    out_path = RUNS_DIR / f"{args.model}_eval.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\n=== {args.model} ===")
    print(f"Video accuracy: {video_acc:.3f}  |  F1 (macro): {f1:.3f}")
    print(f"Время на видео: {time_per_video*1000:.1f} мс  |  Размер модели: {model_size_mb:.1f} MB")
    print(f"Сохранено: {out_path}")


if __name__ == "__main__":
    main()
