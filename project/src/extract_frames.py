"""
Шаг 2. Превращаем видео в набор кадров-картинок.

Каждое видео -> N равномерно распределённых кадров (по умолчанию 8).
Так задача "распознать действие на видео" сводится к обычной
классификации изображений, что сильно упрощает обучение и позволяет
использовать стандартные картиночные архитектуры (ResNet, MobileNet,
EfficientNet, DenseNet, ViT).

Запуск:
    python src/extract_frames.py
"""

from pathlib import Path
import cv2
from tqdm import tqdm

RAW_DIR = Path("data/raw")
FRAMES_DIR = Path("data/frames")
FRAMES_PER_VIDEO = 8


def extract_frames(video_path: Path, out_dir: Path, n_frames: int = FRAMES_PER_VIDEO):
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return 0

    # индексы кадров, равномерно распределённые по всему видео
    indices = [int(i * total / n_frames) for i in range(n_frames)]
    saved = 0
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        out_path = out_dir / f"{video_path.stem}_f{saved:02d}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved += 1
    cap.release()
    return saved


if __name__ == "__main__":
    if not RAW_DIR.exists():
        raise RuntimeError("Нет папки data/raw -- сначала запустите download_data.py")

    classes = sorted([p.name for p in RAW_DIR.iterdir() if p.is_dir()])
    print(f"Классы: {classes}")

    for cls in classes:
        src_dir = RAW_DIR / cls
        dst_dir = FRAMES_DIR / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        videos = list(src_dir.glob("*.avi")) + list(src_dir.glob("*.mp4"))
        for v in tqdm(videos, desc=cls):
            extract_frames(v, dst_dir)

    print(f"\nГотово! Кадры лежат в {FRAMES_DIR}/<ClassName>/<video>_fNN.jpg")
