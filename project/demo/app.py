"""
Шаг 7. Демо-приложение.

Загружаешь видео -> приложение достаёт 8 кадров -> лучшая модель
предсказывает действие -> выводит класс, уверенность и топ-3
альтернативы. Каждый запрос сохраняется в history.json (это и есть
"вывод статистики / история запусков" из задания).

Перед запуском поменяйте BEST_MODEL на имя модели, которая оказалась
лучшей после compare_models.py (например "efficientnet_b0").

Запуск:
    python demo/app.py
Откроется локальная ссылка вида http://127.0.0.1:7860
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F
import gradio as gr
from PIL import Image
from torchvision import transforms

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

BEST_MODEL = "mobilenetv3"  # <-- поменять на реально лучшую модель
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
HISTORY_PATH = Path(__file__).resolve().parent / "history.json"
IMG_SIZE = 224
N_FRAMES = 8

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

eval_tf = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_model():
    ckpt = torch.load(MODELS_DIR / f"{BEST_MODEL}.pt", map_location=device)
    model = timm.create_model(ckpt["timm_name"], pretrained=False, num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt["classes"]


model, classes = load_model()


def extract_frames(video_path, n_frames=N_FRAMES):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    indices = [int(i * total / n_frames) for i in range(n_frames)] if total > 0 else []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(frame_rgb))
    cap.release()
    return frames


def append_history(entry):
    history = []
    if HISTORY_PATH.exists():
        with open(HISTORY_PATH) as f:
            history = json.load(f)
    history.append(entry)
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)


def predict(video_path):
    if video_path is None:
        return "Загрузите видео", {}

    t0 = time.time()
    frames = extract_frames(video_path)
    if not frames:
        return "Не удалось прочитать видео", {}

    probs_list = []
    with torch.no_grad():
        for img in frames:
            x = eval_tf(img).unsqueeze(0).to(device)
            logits = model(x)
            probs = F.softmax(logits, dim=1).cpu().numpy()[0]
            probs_list.append(probs)

    avg_probs = np.mean(probs_list, axis=0)
    elapsed = time.time() - t0

    top_idx = np.argsort(avg_probs)[::-1][:3]
    result = {classes[i]: float(avg_probs[i]) for i in top_idx}

    entry = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "video": Path(video_path).name,
        "predicted_class": classes[int(np.argmax(avg_probs))],
        "confidence": float(np.max(avg_probs)),
        "top3": result,
        "inference_time_sec": round(elapsed, 3),
    }
    append_history(entry)

    label = f"{entry['predicted_class']} (уверенность {entry['confidence']*100:.1f}%)"
    return label, result


demo = gr.Interface(
    fn=predict,
    inputs=gr.File(label="Загрузите видео с действием (.avi/.mp4)", type="filepath"),
    outputs=[
        gr.Textbox(label="Предсказанное действие"),
        gr.Label(label="Топ-3 вероятности"),
    ],
    title="Распознавание действий человека на видео",
    description=f"Модель: {BEST_MODEL}. Классы: {', '.join(classes) if classes else '...'}",
)

if __name__ == "__main__":
    demo.launch()
