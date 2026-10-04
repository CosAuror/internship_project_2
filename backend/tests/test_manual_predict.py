"""
test_predict.py — тестовый скрипт для ручной проверки API.
Отправляет изображение на POST /api/v1/predict и печатает результат.
"""
import json
import sys
import urllib.request
from pathlib import Path

# Тестовое изображение — из папки val или train
base_dir = Path(__file__).resolve().parent.parent.parent  # retail-cv
dataset_dir = base_dir / "ml" / "datasets" / "coco128" / "images" / "val"
if not dataset_dir.exists():
    dataset_dir = base_dir / "ml" / "datasets" / "coco128" / "images" / "train"
images = list(dataset_dir.glob("*.jpg"))

if not images:
    print("Нет изображений в", dataset_dir)
    sys.exit(1)

img_path = images[0]
print(f"Тест с: {img_path.name}")

boundary = "---RetailCVBoundary123"
with open(img_path, "rb") as f:
    img_data = f.read()

body = (
    f"--{boundary}\r\n"
    'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
    "Content-Type: image/jpeg\r\n\r\n"
).encode() + img_data + f"\r\n--{boundary}--\r\n".encode()

req = urllib.request.Request(
    "http://localhost:8000/api/v1/predict",
    data=body,
    headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
)

try:
    with urllib.request.urlopen(req) as resp:
        data = json.load(resp)
        print(f"Размер: {data['image']['width']} x {data['image']['height']}")
        print(f"Время инференса: {data['inference_time_ms']:.0f} мс")
        print(f"Найдено объектов: {data['count']}")
        for d in data["detections"][:5]:
            print(f"  {d['class_name']:20s} {d['confidence_percent']:5.0f}%  bbox={d['bbox']}")
except Exception as e:
    print(f"Ошибка: {e}")
    sys.exit(1)

print("\n✓ API работает корректно")
