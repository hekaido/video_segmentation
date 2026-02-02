# Object detection on video: YOLO vs Faster R-CNN (ResNet-50 FPN)

Тестовое задание: сравнение двух разных архитектур детекции объектов на видео `crowd.mp4` с возможностью выбора алгоритма инференса, фильтрацией любых COCO-классов и сохранением результирующего видео с боксами/лейблами/уверенностью.

## Что внутри

- **Две архитектуры**:
  - **YOLO**: `ultralytics` (семейство YOLO, предобученные веса COCO)
  - **Faster R-CNN (ResNet-50 FPN)**: `torchvision` (предобученные веса COCO)
- **Единый пайплайн** для обоих алгоритмов:
  - чтение видео (OpenCV)
  - инференс (детектор)
  - отрисовка боксов/подписей
  - сохранение итогового видео (OpenCV VideoWriter)
- **CLI**:
  - выбор модели `--model yolo|fasterrcnn`
  - фильтрация по одному/нескольким COCO-классам `--classes person,car`
  - пороги `--conf`
  - устройство `--device cpu|cuda|mps|auto`

## Установка

Рекомендуется Python **3.10–3.12**.

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

pip install -r requirements.txt
```

> При первом запуске модели автоматически скачают предобученные веса (нужен интернет).

### Вариант запуска без установки пакета (рекомендуется для тестового)

Проект использует `src/`-layout, поэтому самый простой кроссплатформенный способ запуска без `pip install -e .`:

```bash
python run.py --help
```

### Вариант с установкой (опционально)

Если хотите запускать как модуль/консольную команду:

```bash
pip install -e .
```

## Запуск

Положите входной файл в корень проекта или укажите путь:

```bash
python run.py \
  --model yolo \
  --input crowd.mp4 \
  --output out_yolo.mp4 \
  --classes person \
  --conf 0.25
```

Faster R-CNN:

```bash
python run.py \
  --model fasterrcnn \
  --input crowd.mp4 \
  --output out_frcnn.mp4 \
  --classes person \
  --conf 0.5
```

Пример фильтрации нескольких классов COCO:

```bash
python run.py --model yolo --input crowd.mp4 --output out.mp4 --classes person,bicycle,car
```

## Результаты и метрики

После обработки печатается краткий summary:
- число обработанных кадров
- средняя latency на кадр (мс): **preprocess**, **inference**, **postprocess**, **total**
- итоговый **FPS** (по total)

## Отчёт

См. `REPORT.md`.

