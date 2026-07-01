"""
Общий Dataset-класс на основе data/splits.csv.
Используется и в train.py, и в evaluate.py, чтобы не дублировать код.
"""

from pathlib import Path
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset


class FrameDataset(Dataset):
    def __init__(self, csv_path: str, split: str, class_to_idx: dict, transform=None):
        df = pd.read_csv(csv_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.class_to_idx = class_to_idx
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["frame_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = self.class_to_idx[row["class"]]
        return img, label


def get_classes(csv_path: str):
    df = pd.read_csv(csv_path)
    classes = sorted(df["class"].unique().tolist())
    class_to_idx = {c: i for i, c in enumerate(classes)}
    return classes, class_to_idx
