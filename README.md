# Retail CV — Инвентаризация по фотографии

> ⚠️ **ВАЖНОЕ ПРЕДУПРЕЖДЕНИЕ О НАЗНАЧЕНИИ ПРОЕКТА:**  
> Модель в проекте обучена на демонстрационной выборке **COCO128**. Данный проект является **демонстрацией сквозного инженерного пайплайна** (ML-пайплайн → REST API инференса на FastAPI → интерактивный веб-интерфейс на React), а **не готовым промышленным решением задачи инвентаризации товаров на полках магазинов**.
> 
> Исходные веса `yolov8n.pt` уже предобучены разработчиками Ultralytics на полном датасете COCO train2017, куда целиком входят изображения COCO128. Вследствие этой **утечки данных (data leakage)** валидационные метрики являются смещёнными (оптимистичными), а отложенная выборка из **26 изображений слишком мала** для надёжных статистических выводов о качестве детекции в реальном ритейле.

---

## Демонстрация интерфейса

![Интерфейс приложения](docs/ui_screenshot.png)

---

## Структура проекта

```
retail-cv/
├── ml/                        # Обучение модели
│   ├── prepare_dataset.py     # Загрузка и проверка COCO128
│   ├── train.py               # Дообучение YOLOv8
│   ├── evaluate.py            # Метрики → metrics.json, metrics_baseline.json
│   ├── data.yaml              # Конфиг датасета
│   └── requirements.txt
├── backend/                   # FastAPI-сервис
│   ├── app/
│   │   ├── main.py            # FastAPI-приложение
│   │   ├── inference.py       # Обёртка YOLOv8
│   │   ├── schemas.py         # Pydantic-модели
│   │   └── config.py          # Конфиг из .env
│   ├── tests/
│   │   ├── test_api.py        # pytest тесты (16/16)
│   │   └── test_manual_predict.py
│   ├── models/                # Веса модели (best.pt)
│   ├── requirements.txt
│   ├── Dockerfile             # ⚠ не тестировался локально
│   └── .env.example
├── frontend/                  # React + Vite UI
│   ├── src/
│   │   ├── App.tsx
│   │   ├── components/        # UploadZone, ConfSlider, ImageCanvas, SidePanel
│   │   ├── api/predict.ts     # API-клиент
│   │   └── types/api.ts       # TypeScript-типы
│   ├── scripts/
│   │   └── take_screenshot.js # Puppeteer скрипт для снятия скриншота
│   ├── Dockerfile             # ⚠ не тестировался локально
│   └── .env.example
├── docs/                      # Документация и отчёты
│   ├── final_report.md        # Итоговый отчёт
│   ├── walkthrough.md         # Инструкция и результаты
│   └── ui_screenshot.png      # Скриншот веб-интерфейса
├── docker-compose.yml         # ⚠ не тестировался локально
├── .env.example
├── LICENSE                    # AGPL-3.0
└── README.md
```

---

## Датасет

**COCO128** (первые 128 изображений COCO train2017)
- **Лицензия:** Creative Commons Attribution 4.0 (CC BY 4.0)
- **Источник:** [cocodataset.org](https://cocodataset.org) / [Ultralytics](https://github.com/ultralytics/assets)
- **Классы:** 80 (person, bicycle, car, bottle, cup, bowl, banana, apple, pizza, donut и др.)
- **Размер:** ~7 МБ, скачивается автоматически
- **Почему не SKU-110K:** академическая некоммерческая лицензия Trax, 1 класс `object`, 13 ГБ
- **Куда делись 2 изображения (100 + 26 = 126 vs 128):** В исходном архиве `coco128.zip` содержится 128 файлов картинок и 128 файлов меток. Однако 2 изображения (`000000000508.jpg` и `000000000250.jpg`) являются фоновыми и не имеют файлов аннотаций в `labels/`, а 2 файла аннотаций (`000000000656.txt` и `000000000659.txt`) не имеют картинок в `images/`. Число парных файлов с разметкой составляет ровно **126**. Скрипт `prepare_dataset.py` разбивает их 80/20 с фиксированным `seed=42`: **100 кадров в train** и **26 кадров в val**.

---

## Python-версия

Проект использует **Python 3.11.16** (venv создан через `uv`).
Torch установлен из CPU-индекса: `https://download.pytorch.org/whl/cpu`.

> Если у вас нет Python 3.11, установите `uv` (`pip install uv`) и выполните:
> ```
> uv venv --python 3.11 .venv --copies
> ```

---

## Быстрый старт (нативный запуск)

### 1. Подготовить окружение

```bash
# В корне retail-cv/
pip install uv          # если ещё не установлен
uv venv --python 3.11 .venv --copies

# Установить ML-зависимости
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r ml/requirements.txt
.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
```

### 2. Обучение модели

```bash
# Подготовить датасет (скачает COCO128 автоматически, ~7 МБ)
.venv\Scripts\python.exe ml/prepare_dataset.py

# Обучить (15 эпох на CPU, ~30–60 мин)
.venv\Scripts\python.exe ml/train.py

# Оценить и скопировать best.pt в backend/models/
.venv\Scripts\python.exe ml/evaluate.py
```

Аргументы `train.py`:
```
--data       путь к data.yaml
--epochs     число эпох (авто: 15 для CPU)
--imgsz      размер изображения (авто: 640)
--batch      размер батча (авто: 4)
--device     cuda/mps/cpu (авто)
--seed       seed (по умолчанию: 42)
```

### 3. Запустить backend

```bash
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Проверка: http://localhost:8000/docs

### 4. Запустить frontend

```bash
cd frontend
npm install
npm run dev
```

Открыть: http://localhost:5173

---

## Пример curl

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -F "file=@test_photo.jpg" \
  -F "conf=0.25" \
  -F "iou=0.45"
```

Ответ:
```json
{
  "image": { "width": 640, "height": 480 },
  "inference_time_ms": 84.3,
  "count": 2,
  "detections": [
    {
      "class_id": 39,
      "class_name": "bottle",
      "confidence": 0.91,
      "confidence_percent": 91.0,
      "bbox": { "x_min": 120.5, "y_min": 80.0, "x_max": 310.2, "y_max": 400.7 },
      "bbox_normalized": { "x_min": 0.188, "y_min": 0.167, "x_max": 0.485, "y_max": 0.835 }
    }
  ]
}
```

---

## API

| Метод | URL | Описание |
|-------|-----|----------|
| POST | `/api/v1/predict` | Инференс (multipart: `file`, opt. `conf`, `iou`) |
| GET | `/api/v1/health` | Статус сервиса и модели |
| GET | `/api/v1/classes` | Список классов модели |
| GET | `/docs` | Swagger UI |

### Коды ошибок

| Код | Причина |
|-----|---------|
| 400 | Битое или пустое изображение |
| 413 | Файл > 10 МБ |
| 415 | Неверный тип файла (не jpg/png/webp) |
| 422 | Некорректные параметры (conf/iou вне диапазона) |
| 503 | Модель не загружена |

---

## Тесты

```bash
cd backend
..\.venv\Scripts\python.exe -m pytest tests/ -v
```

Покрытие: успешный инференс, пустой результат, невалидный файл, слишком большой файл, граничные значения conf, /health, /classes.

---

## Метрики модели

> **Внимание к методологии и ограничениям валидации:**  
> 1. Базовые веса `yolov8n.pt` изначально предобучены на всем COCO train2017 (куда входят изображения COCO128). Поэтому при оценке неизбежно присутствует **утечка данных (data leakage)**, и val-метрики носят оптимистичный характер.
> 2. Отложенная выборка из **26 изображений слишком мала** для надёжных статистических выводов.
> 3. Ниже приведено прямое сравнение исходных весов `yolov8n.pt` и дообученной модели на одних и тех же 26 отложенных тестовых изображениях:

### Сравнение: Базовая модель (yolov8n.pt) vs Дообученная модель (на 26 val-кадрах)

| Модель | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Время оценки |
|---|---|---|---|---|---|
| **Базовая `yolov8n.pt`** | **0.605** | 0.563 | 0.556 | **0.466** | 33.8 с |
| **Дообученная (Fine-tuned, 8 эпох)** | 0.539 | **0.613** | **0.577** | 0.460 | 21.3 с |

> **Вывод:** Дообучение на coco128 не дало значимого улучшения относительно базовой модели: разница в пределах шума на выборке из 26 изображений с утечкой данных. Метрики зафиксированы в `ml/metrics_baseline.json` и `ml/metrics.json`.
> Назначение датасета в данном репозитории — демонстрационный сквозной прогон пайплайна (ML → REST API → UI) в условиях ограниченных ресурсов CPU, а не финальная промышленная модель под конкретную планограмму.

---

## Не проверено: Docker / docker-compose

> ⚠️ **ВАЖНО: Docker и docker-compose НЕ проверялись локально.**  
> На тестовой рабочей станции Docker Desktop не установлен.
> 
> Файлы `backend/Dockerfile`, `frontend/Dockerfile` и `docker-compose.yml` подготовлены по стандартным практикам (многоэтапная сборка Node.js + Nginx, Python 3.11-slim с зависимостями), но **их работоспособность в контейнерах не гарантируется без локального тестирования**.
> 
> Все проверки работоспособности, интеграционные тесты и UI-инференс выполнялись **исключительно в нативном окружении**:
> - Backend: `uvicorn app.main:app --port 8000` в виртуальном окружении Python 3.11
> - Frontend: `npm run dev` на Node.js v22

---

## Что осталось нерешённым (Known Limitations)

1. **Реальный retail-датасет**: Полноценный специализированный датасет (SKU-110K или Roboflow Universe grocery) не был обучен: не хватило времени и GPU; ключ Roboflow можно получить бесплатно, SKU-110K допустим для академического использования.
2. **Контейнеризация (Docker)**: Сборка и запуск в Docker Desktop не тестировались локально.
3. **Проверка UI**: Скриншот веб-интерфейса снят скриптом автоматизации `take_screenshot.js` (через headless Google Chrome), а в качестве тестового фото использован кадр `000000000009.jpg` из обучающей выборки `images/train`.
4. **CPU-инференс**: Время обработки одного кадра на CPU составляет 250–350 мс (для продакшена с высокой нагрузкой рекомендуется GPU).

---

## Документация и отчёты

- [Итоговый отчёт (docs/final_report.md)](docs/final_report.md)
- [Инструкция и разбор (docs/walkthrough.md)](docs/walkthrough.md)
- [Скриншот интерфейса (docs/ui_screenshot.png)](docs/ui_screenshot.png)

---

## Лицензия

- **Исходный код проекта**: GNU Affero General Public License v3.0 ([AGPL-3.0](LICENSE)) / MIT-совместимо
- **Фреймворк YOLOv8 (Ultralytics)**: [AGPL-3.0 License](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)
- **Датасет COCO128**: [Creative Commons Attribution 4.0 (CC BY 4.0)](https://cocodataset.org/#home)

