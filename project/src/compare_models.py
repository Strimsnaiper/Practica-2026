"""
Шаг 6. Собираем результаты всех 5 моделей в одну таблицу сравнения
(ровно по шаблону из методички) и выбираем лучшую модель.

Запускать после того, как для всех 5 моделей отработали train.py и
evaluate.py.

Запуск:
    python src/compare_models.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

RUNS_DIR = Path("runs")
REPORT_DIR = Path("report")


def main():
    REPORT_DIR.mkdir(exist_ok=True)

    eval_files = sorted(RUNS_DIR.glob("*_eval.json"))
    if not eval_files:
        raise RuntimeError("Нет файлов *_eval.json в runs/ -- сначала запустите evaluate.py для каждой модели")

    rows = []
    all_results = {}
    for f in eval_files:
        with open(f) as fh:
            r = json.load(fh)
        all_results[r["model"]] = r
        rows.append({
            "Модель": r["model"],
            "Video accuracy": round(r["video_accuracy"], 3),
            "Frame accuracy": round(r["frame_accuracy"], 3),
            "Precision (macro)": round(r["precision_macro"], 3),
            "Recall (macro)": round(r["recall_macro"], 3),
            "F1 (macro)": round(r["f1_macro"], 3),
            "Время/видео, мс": round(r["time_per_video_sec"] * 1000, 1),
            "Размер модели, MB": round(r["model_size_mb"], 1),
        })

    table = pd.DataFrame(rows).sort_values("Video accuracy", ascending=False)
    table.to_csv(REPORT_DIR / "comparison_table.csv", index=False)

    print("\n=== Таблица сравнения архитектур ===")
    print(table.to_string(index=False))

    best_model = table.iloc[0]["Модель"]
    print(f"\nЛучшая модель по accuracy: {best_model}")

    # confusion matrix лучшей модели
    r = all_results[best_model]
    cm = r["confusion_matrix"]
    classes = r["classes"]
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", xticklabels=classes, yticklabels=classes, cmap="Blues")
    plt.title(f"Confusion matrix: {best_model}")
    plt.xlabel("Предсказано")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix_best_model.png", dpi=150)
    print(f"Confusion matrix сохранена: {REPORT_DIR / 'confusion_matrix_best_model.png'}")

    # markdown-таблица для отчёта
    with open(REPORT_DIR / "comparison_table.md", "w") as f:
        f.write(table.to_markdown(index=False))

    print(f"\nВсё готово. Файлы для отчёта лежат в {REPORT_DIR}/")


if __name__ == "__main__":
    main()
