# Распознавание действий человека на видео

Практический проект: классификация действия человека по короткому
видеоролику. Датасет — 5 классов из урезанной версии UCF101 на Kaggle
(CricketShot, PlayingCello, Punch, ShavingBeard, TennisSwing),
сравниваются 5 предобученных архитектур-классификаторов изображений
(кадры видео).

## Установка

Рекомендуется Google Colab (бесплатный GPU) — там ничего локально
ставить не нужно, кроме зависимостей:

```bash
pip install -r requirements.txt
```

Если работаете в Colab: загрузите папку `project/` целиком (или
склонируйте из своего репозитория), затем `%cd project` в первой
ячейке.

## Порядок запуска (по шагам)

### 1. Скачать датасет
Скачивание через Kaggle API в проекте не используется (пакет `kaggle`
нестабилен). Скачайте вручную:
1. Откройте https://www.kaggle.com/datasets/abdallahwagih/ucf101-videos
2. Нажмите **Download**
3. Распакуйте архив в `data/kaggle_download/` (внутри появятся папки
   `train/` и `test/` с `.avi` файлами)

Затем:
```bash
python src/download_data.py
```
→ появится `data/raw/<ClassName>/*.avi`, разложенные по 5 классам:
CricketShot, PlayingCello, Punch, ShavingBeard, TennisSwing.

### 2. Нарезать видео на кадры
```bash
python src/extract_frames.py
```
→ появится `data/frames/<ClassName>/*.jpg` (по 8 кадров на видео).

### 3. Сделать train/val/test split
```bash
python src/make_split.py
```
→ появится `data/splits.csv`. Разбиение сделано **по видео**, чтобы
кадры одного ролика не попали одновременно в train и test.

### 4. Обучить все 5 моделей (по очереди)
```bash
python src/train.py --model resnet18
python src/train.py --model mobilenetv3
python src/train.py --model efficientnet_b0
python src/train.py --model densenet121
python src/train.py --model vit_tiny
```
Каждая команда сохраняет чекпоинт в `models/<name>.pt` и лог обучения
в `runs/<name>_train_log.json`. На GPU в Colab одна модель обучается
примерно 5–15 минут (5 эпох).

### 5. Оценить все 5 моделей на тесте
```bash
python src/evaluate.py --model resnet18
python src/evaluate.py --model mobilenetv3
python src/evaluate.py --model efficientnet_b0
python src/evaluate.py --model densenet121
python src/evaluate.py --model vit_tiny
```
Для каждой сохраняется `runs/<name>_eval.json` с accuracy, precision,
recall, F1, confusion matrix, скоростью инференса и размером модели.

### 6. Собрать сравнительную таблицу и выбрать лучшую модель
```bash
python src/compare_models.py
```
→ `report/comparison_table.csv`, `report/comparison_table.md`,
`report/confusion_matrix_best_model.png`.
Терминал выведет имя лучшей модели — впишите его в `demo/app.py`
в переменную `BEST_MODEL`.

### 7. Запустить демо-приложение
```bash
python demo/app.py
```
Откроется веб-интерфейс: загружаете видео → получаете предсказанное
действие + топ-3 вероятности. Каждый запрос сохраняется в
`demo/history.json`.

## Структура проекта

```
project/
  data/            # видео, кадры, splits.csv (не хранить в git, большие файлы)
  src/
    download_data.py
    extract_frames.py
    make_split.py
    dataset.py
    train.py
    evaluate.py
    compare_models.py
  demo/
    app.py         # gradio-демо
    history.json   # появится после первых запросов
  models/          # чекпоинты .pt (по одному на архитектуру)
  runs/            # логи обучения и оценки (.json)
  report/          # таблица сравнения, confusion matrix, для отчёта
  requirements.txt
  README.md
```

## Что писать в итоговом отчёте

Используйте структуру из методических рекомендаций (раздел 8):
1. Постановка задачи — распознавание действия по видео, зачем это нужно.
2. Датасет — урезанная версия UCF101 (Kaggle: abdallahwagih/ucf101-videos),
   5 классов, объём, тип разметки (метка класса зашита в имени видеофайла).
3. Предобработка — нарезка на 8 кадров/видео, split по видео (70/15/15).
4. Список архитектур и почему выбраны именно эти (см. таблицу ниже).
5. Таблица сравнения — `report/comparison_table.md`, вставить как есть.
6. Confusion matrix лучшей модели — `report/confusion_matrix_best_model.png`.
7. Минимум 3 удачных и 3 ошибочных примера — возьмите видео из test,
   где предсказание совпало / не совпало с истинным классом
   (можно найти по `runs/<best_model>_eval.json`, сравнив predicted vs true).
8. Вывод — какая модель лучше по балансу качество/скорость/размер,
   можно ли использовать систему на практике, что улучшить (больше
   данных, больше эпох, другие аугментации).

### Архитектуры (для раздела «почему выбраны»)

| Модель | Идея | Почему в сравнении |
|---|---|---|
| ResNet18 | Остаточные связи, надёжный baseline | Точка отсчёта, хорошо изучена |
| MobileNetV3 | Лёгкая архитектура для мобильных устройств | Показывает разницу скорость/качество |
| EfficientNet-B0 | Сбалансированное масштабирование глубины/ширины/разрешения | Обычно лучшее соотношение качество/размер |
| DenseNet121 | Каждый слой переиспользует признаки предыдущих | Хорошо на малых данных |
| ViT-Tiny | Transformer-attention вместо свёрток | Сравнение CNN vs transformer подходов |

## Частые проблемы

- **Пакет `kaggle` падает с ошибкой `ModuleNotFoundError: kagglesdk...`**
  — известный баг сборки на PyPI. Не тратьте на это время, в проекте
  используется ручное скачивание датасета через браузер (см. шаг 1).
- **`python src/download_data.py` не находит .avi файлы** — проверьте,
  что архив с Kaggle распакован именно в `data/kaggle_download/` и что
  внутри видно папки `train/`/`test/` с `.avi` файлами
  (`dir data/kaggle_download/train` в Windows).
- **Долго обучается на CPU** — обязательно проверьте, что PyTorch видит
  GPU: `python -c "import torch; print(torch.cuda.is_available())"`
  должно вывести `True`.
