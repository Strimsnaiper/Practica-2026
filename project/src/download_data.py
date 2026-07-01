"""
Шаг 1. Подготовка датасета UCF101 (урезанная версия с Kaggle:
abdallahwagih/ucf101-videos).

ВАЖНО: этот конкретный датасет на Kaggle содержит не все 101 класс
UCF101, а только 5: CricketShot, PlayingCello, Punch, ShavingBeard,
TennisSwing. Видео лежат вперемешку в папках train/ и test/, а
название класса зашито в имени файла (v_CricketShot_g08_c01.avi),
а не вынесено в отдельную папку.

Скачивание через Kaggle API в этом проекте не используется (пакет
`kaggle` на момент подготовки проекта был нестабилен на некоторых
машинах) -- датасет скачивается вручную через браузер:

1) Откройте https://www.kaggle.com/datasets/abdallahwagih/ucf101-videos
2) Нажмите Download, распакуйте архив в data/kaggle_download/
   (внутри должны появиться папки train/ и test/ с .avi файлами)

Запуск:
    python src/download_data.py

Результат: в data/raw/<ClassName>/ появятся видео, разложенные по
папкам классов на основе имени файла.
"""

import shutil
from pathlib import Path

# Все 5 классов, которые реально есть в этом датасете -- используем все,
# раз их всего 5 (это и есть минимальный набор для честного сравнения
# 5 архитектур на разных действиях).
CLASSES = [
    "CricketShot",
    "PlayingCello",
    "Punch",
    "ShavingBeard",
    "TennisSwing",
]

DOWNLOAD_DIR = Path("data/kaggle_download")
RAW_DIR = Path("data/raw")


def class_from_filename(filename: str) -> str | None:
    # v_CricketShot_g08_c01.avi -> CricketShot
    parts = filename.split("_")
    if len(parts) < 2:
        return None
    return parts[1]


def copy_selected_classes():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    counts = {c: 0 for c in CLASSES}

    video_files = list(DOWNLOAD_DIR.rglob("*.avi")) + list(DOWNLOAD_DIR.rglob("*.mp4"))
    if not video_files:
        raise RuntimeError(
            f"В {DOWNLOAD_DIR} не найдено .avi/.mp4 файлов. "
            "Проверьте, что архив распакован именно туда."
        )

    for v in video_files:
        cls = class_from_filename(v.name)
        if cls not in CLASSES:
            continue
        dst_dir = RAW_DIR / cls
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(v, dst_dir / v.name)
        counts[cls] += 1

    return counts


if __name__ == "__main__":
    if not DOWNLOAD_DIR.exists() or not any(DOWNLOAD_DIR.rglob("*.avi")):
        raise RuntimeError(
            f"Не найдено видео в {DOWNLOAD_DIR}. "
            "Скачайте датасет вручную с Kaggle и распакуйте архив в эту папку "
            "(должны появиться подпапки train/ и test/ с .avi файлами)."
        )

    counts = copy_selected_classes()
    print("Скопировано видео по классам:")
    for cls, n in counts.items():
        print(f"  {cls}: {n}")
    print("\nГотово! Видео лежат в data/raw/<ClassName>/")
