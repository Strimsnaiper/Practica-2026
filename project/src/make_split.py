"""
Шаг 3. Разбиение на train/validation/test.

Важно: делим по ВИДЕО, а не по отдельным кадрам. Иначе кадры одного и
того же видеоролика попадут и в train, и в test -- это утечка данных
(data leakage), модель просто запомнит конкретное видео вместо того,
чтобы учиться распознавать действие. Методичка отдельно предупреждает
об этой ошибке.

Запуск:
    python src/make_split.py

Результат: data/splits.csv со столбцами:
    frame_path, video_id, class, split
"""

import random
from pathlib import Path
import pandas as pd

FRAMES_DIR = Path("data/frames")
OUT_CSV = Path("data/splits.csv")

SEED = 42
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
# TEST_RATIO = 0.15 (остаток)

random.seed(SEED)


def video_id_from_frame(frame_path: Path) -> str:
    # имя файла вида: v_PushUps_g01_c01_f03.jpg -> video_id = v_PushUps_g01_c01
    return frame_path.stem.rsplit("_f", 1)[0]


if __name__ == "__main__":
    if not FRAMES_DIR.exists():
        raise RuntimeError("Нет папки data/frames -- сначала запустите extract_frames.py")

    rows = []
    classes = sorted([p.name for p in FRAMES_DIR.iterdir() if p.is_dir()])

    for cls in classes:
        frame_paths = list((FRAMES_DIR / cls).glob("*.jpg"))
        # группируем кадры по видео
        video_ids = sorted(set(video_id_from_frame(p) for p in frame_paths))
        random.shuffle(video_ids)

        n = len(video_ids)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        split_by_video = {}
        for i, vid in enumerate(video_ids):
            if i < n_train:
                split_by_video[vid] = "train"
            elif i < n_train + n_val:
                split_by_video[vid] = "val"
            else:
                split_by_video[vid] = "test"

        for p in frame_paths:
            vid = video_id_from_frame(p)
            rows.append({
                "frame_path": str(p),
                "video_id": vid,
                "class": cls,
                "split": split_by_video[vid],
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print(df.groupby(["class", "split"]).size().unstack(fill_value=0))
    print(f"\nВсего кадров: {len(df)}. Сохранено в {OUT_CSV}")
