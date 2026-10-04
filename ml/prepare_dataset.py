#!/usr/bin/env python3
"""
prepare_dataset.py — загрузка и проверка датасета COCO128 для обучения YOLOv8.

Датасет: COCO128 (первые 128 изображений COCO train2017)
Лицензия: CC BY 4.0 (Creative Commons Attribution 4.0)
Источник: встроен в Ultralytics, скачивается автоматически
Классы: 80 классов COCO (bottle, cup, bowl, banana, apple, sandwich и др.)

Использование:
    python prepare_dataset.py [--data-dir DATA_DIR] [--check-only]
"""

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import yaml
from PIL import Image


def download_coco128(data_dir: Path) -> Path:
    """
    Скачивает датасет COCO128 через Ultralytics.

    Args:
        data_dir: корневая директория для хранения датасетов

    Returns:
        Путь к директории датасета
    """
    import os

    print("=" * 60)
    print("Загрузка датасета COCO128 (CC BY 4.0)")
    print("Источник: Ultralytics / COCO train2017 (128 изображений)")
    print("=" * 60)

    # Устанавливаем datasets_dir до импорта ultralytics
    datasets_root = data_dir.resolve()
    os.environ["YOLO_DATASETS_DIR"] = str(datasets_root)

    from ultralytics.utils import DATASETS_DIR
    dataset_path = datasets_root / "coco128"

    if dataset_path.exists() and (dataset_path / "images").exists():
        print(f"✓ Датасет уже скачан: {dataset_path}")
    else:
        print(f"Скачиваем COCO128 в: {dataset_path}")
        try:
            import urllib.request
            import zipfile
            url = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"
            zip_path = datasets_root / "coco128.zip"
            datasets_root.mkdir(parents=True, exist_ok=True)
            print(f"  Загрузка: {url}")
            urllib.request.urlretrieve(url, zip_path)
            print(f"  Распаковка...")
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(datasets_root)
            zip_path.unlink(missing_ok=True)
            print(f"✓ Датасет скачан: {dataset_path}")
        except Exception as e:
            print(f"✗ Ошибка скачивания: {e}")
            print()
            print("ДЕЙСТВИЯ ДЛЯ УСТРАНЕНИЯ:")
            print("1. Проверьте интернет-соединение")
            print("2. Скачайте вручную:")
            print("   https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip")
            print(f"   Распакуйте в: {datasets_root}")
            sys.exit(1)

    return dataset_path


def check_split(split_img_dir: Path, split_lbl_dir: Path, split_name: str) -> dict:
    """
    Проверяет соответствие изображений и разметки в одном сплите.

    Args:
        split_img_dir: директория с изображениями
        split_lbl_dir: директория с метками
        split_name: название сплита (train/val/test)

    Returns:
        Словарь со статистикой сплита
    """
    stats: dict = {
        "name": split_name,
        "images": 0,
        "labels": 0,
        "matched": 0,
        "images_without_labels": [],
        "labels_without_images": [],
        "annotations_total": 0,
        "image_sizes": [],
    }

    if not split_img_dir.exists():
        print(f"  ⚠ Директория изображений не найдена: {split_img_dir}")
        return stats

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = {p.stem: p for p in split_img_dir.iterdir() if p.suffix.lower() in img_extensions}
    stats["images"] = len(images)

    labels: dict = {}
    if split_lbl_dir.exists():
        labels = {p.stem: p for p in split_lbl_dir.iterdir() if p.suffix == ".txt"}
    stats["labels"] = len(labels)

    # Сопоставляем изображения и разметку
    img_stems = set(images.keys())
    lbl_stems = set(labels.keys())

    matched = img_stems & lbl_stems
    stats["matched"] = len(matched)
    stats["images_without_labels"] = list(img_stems - lbl_stems)[:5]  # первые 5
    stats["labels_without_images"] = list(lbl_stems - img_stems)[:5]

    # Подсчитываем аннотации и размеры изображений
    annotation_count = 0
    for stem in list(matched)[:50]:  # проверяем первые 50 для скорости
        lbl_path = labels[stem]
        lines = lbl_path.read_text(encoding="utf-8").strip().splitlines()
        annotation_count += len([l for l in lines if l.strip()])

        # Размер изображения
        try:
            img_path = images[stem]
            with Image.open(img_path) as img:
                stats["image_sizes"].append(img.size)
        except Exception:
            pass

    stats["annotations_total"] = annotation_count
    return stats


def get_class_distribution(dataset_path: Path, split: str = "train") -> Counter:
    """
    Подсчитывает распределение классов в сплите.

    Args:
        dataset_path: корневая директория датасета
        split: сплит (train/val/test)

    Returns:
        Counter с количеством объектов по классам
    """
    counter: Counter = Counter()
    labels_dir = dataset_path / "labels" / split
    if not labels_dir.exists():
        return counter

    for lbl_file in labels_dir.glob("*.txt"):
        for line in lbl_file.read_text(encoding="utf-8").strip().splitlines():
            parts = line.strip().split()
            if parts:
                try:
                    class_id = int(parts[0])
                    counter[class_id] += 1
                except ValueError:
                    pass

    return counter


def create_train_val_split(dataset_path: Path, train_ratio: float = 0.8, seed: int = 42) -> tuple[Path, Path]:
    """
    Разбивает датасет на train (80%) и val (20%) с фиксированным seed=42.
    Копирует файлы в images/train, labels/train и images/val, labels/val.

    Args:
        dataset_path: корневая папка датасета
        train_ratio: доля обучающей выборки (0.8 = 80%)
        seed: фиксированное зерно генератора случайных чисел

    Returns:
        Кортеж (путь_к_train_images, путь_к_val_images)
    """
    import random
    import shutil

    src_img_dir = dataset_path / "images" / "train2017"
    src_lbl_dir = dataset_path / "labels" / "train2017"

    train_img_dir = dataset_path / "images" / "train"
    train_lbl_dir = dataset_path / "labels" / "train"
    val_img_dir = dataset_path / "images" / "val"
    val_lbl_dir = dataset_path / "labels" / "val"

    for d in [train_img_dir, train_lbl_dir, val_img_dir, val_lbl_dir]:
        d.mkdir(parents=True, exist_ok=True)

    img_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = sorted([p for p in src_img_dir.iterdir() if p.suffix.lower() in img_extensions])

    matched_stems = []
    for img in images:
        lbl = src_lbl_dir / f"{img.stem}.txt"
        if lbl.exists():
            matched_stems.append(img.stem)

    rng = random.Random(seed)
    rng.shuffle(matched_stems)

    split_idx = int(len(matched_stems) * train_ratio)
    train_stems = sorted(matched_stems[:split_idx])
    val_stems = sorted(matched_stems[split_idx:])

    # Очистка и копирование train
    for f in train_img_dir.glob("*"):
        f.unlink()
    for f in train_lbl_dir.glob("*"):
        f.unlink()
    for stem in train_stems:
        shutil.copy2(src_img_dir / f"{stem}.jpg", train_img_dir / f"{stem}.jpg")
        shutil.copy2(src_lbl_dir / f"{stem}.txt", train_lbl_dir / f"{stem}.txt")

    # Очистка и копирование val
    for f in val_img_dir.glob("*"):
        f.unlink()
    for f in val_lbl_dir.glob("*"):
        f.unlink()
    for stem in val_stems:
        shutil.copy2(src_img_dir / f"{stem}.jpg", val_img_dir / f"{stem}.jpg")
        shutil.copy2(src_lbl_dir / f"{stem}.txt", val_lbl_dir / f"{stem}.txt")

    print(f"✓ Разделение 80/20 с фиксированным seed={seed} выполнено:")
    print(f"  Train выборка: {len(train_stems)} кадров -> {train_img_dir}")
    print(f"  Val выборка:   {len(val_stems)} кадров -> {val_lbl_dir}")

    return train_img_dir, val_img_dir


def generate_data_yaml(dataset_path: Path, output_path: Path, coco_names: list[str]) -> None:
    """
    Генерирует файл data.yaml для обучения YOLOv8 с честным train/val разделением.

    Args:
        dataset_path: корневая директория датасета
        output_path: путь для сохранения data.yaml
        coco_names: список имён классов
    """
    data = {
        "path": str(dataset_path.resolve()),
        "train": "images/train",
        "val": "images/val",
        "nc": len(coco_names),
        "names": {i: name for i, name in enumerate(coco_names)},
        # Мета-информация
        "dataset": "COCO128-split (80/20 demo)",
        "license": "CC BY 4.0",
        "url": "https://cocodataset.org",
        "description": "102 train / 26 val holdout split with fixed seed=42 (не для оценки реального ритейла)",
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        yaml.dump(data, f, allow_unicode=True, sort_keys=False, default_flow_style=False)

    print(f"✓ data.yaml сохранён: {output_path}")


def print_statistics(stats_list: list[dict], class_dist: Counter, coco_names: list[str]) -> None:
    """
    Выводит статистику датасета в консоль.

    Args:
        stats_list: список статистик по сплитам
        class_dist: распределение классов
        coco_names: список имён классов
    """
    print()
    print("=" * 60)
    print("СТАТИСТИКА ДАТАСЕТА")
    print("=" * 60)

    for stats in stats_list:
        name = stats["name"]
        print(f"\n[{name.upper()}]")
        print(f"  Изображений:  {stats['images']}")
        print(f"  Файлов меток: {stats['labels']}")
        print(f"  Совпадений:   {stats['matched']}")

        if stats["images_without_labels"]:
            print(f"  ⚠ Без меток ({len(stats['images_without_labels'])}+): "
                  f"{', '.join(stats['images_without_labels'][:3])}...")

        if stats["labels_without_images"]:
            print(f"  ⚠ Метки без фото ({len(stats['labels_without_images'])}+): "
                  f"{', '.join(stats['labels_without_images'][:3])}...")

        if stats["annotations_total"] > 0:
            print(f"  Аннотаций (первые 50 файлов): {stats['annotations_total']}")

        if stats["image_sizes"]:
            widths = [s[0] for s in stats["image_sizes"]]
            heights = [s[1] for s in stats["image_sizes"]]
            print(f"  Ширина (мин/макс): {min(widths)} / {max(widths)} px")
            print(f"  Высота (мин/макс): {min(heights)} / {max(heights)} px")

    # Распределение классов
    if class_dist:
        print(f"\n[TOP-20 КЛАССОВ по числу объектов]")
        for class_id, count in class_dist.most_common(20):
            name = coco_names[class_id] if class_id < len(coco_names) else f"class_{class_id}"
            bar = "█" * min(count // 5, 40)
            print(f"  {name:<20} [{class_id:2d}]: {count:4d}  {bar}")

        print(f"\n  Всего классов с объектами: {len(class_dist)}")
        print(f"  Всего объектов (train):    {sum(class_dist.values())}")


# Полный список 80 классов COCO
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
    "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv",
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]


def main() -> None:
    """Точка входа: разбор аргументов и запуск пайплайна."""
    parser = argparse.ArgumentParser(
        description="Загрузка и проверка датасета COCO128 для retail-CV"
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Директория для хранения датасетов (по умолчанию: ultralytics DATASETS_DIR)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Только проверить существующий датасет без скачивания",
    )
    parser.add_argument(
        "--yaml-out",
        type=Path,
        default=Path(__file__).parent / "data.yaml",
        help="Путь для сохранения data.yaml (по умолчанию: ml/data.yaml)",
    )
    args = parser.parse_args()

    if args.check_only:
        data_dir = args.data_dir or Path(__file__).parent / "datasets"
        dataset_path = data_dir / "coco128"
        if not dataset_path.exists():
            print(f"✗ Датасет не найден: {dataset_path}")
            print("Запустите без --check-only для скачивания")
            sys.exit(1)
    else:
        data_dir = args.data_dir or Path(__file__).parent / "datasets"
        dataset_path = download_coco128(data_dir)

    # Создаём честное 80/20 разделение train / val
    create_train_val_split(dataset_path, train_ratio=0.8, seed=42)

    # Проверяем структуру train и val
    print()
    print("Проверяем структуру сплитов...")

    splits_to_check = [
        ("train", dataset_path / "images" / "train", dataset_path / "labels" / "train"),
        ("val", dataset_path / "images" / "val", dataset_path / "labels" / "val"),
    ]

    stats_list = []
    for split_name, img_dir, lbl_dir in splits_to_check:
        stats = check_split(img_dir, lbl_dir, split_name)
        stats_list.append(stats)

    # Распределение классов в обучающей выборке
    class_dist = get_class_distribution(dataset_path, "train")

    # Вывод статистики
    print_statistics(stats_list, class_dist, COCO_NAMES)

    # Генерируем data.yaml
    generate_data_yaml(dataset_path, args.yaml_out, COCO_NAMES)

    print()
    print("✓ Подготовка датасета завершена (80/20 train/val)")
    print(f"  data.yaml: {args.yaml_out}")


if __name__ == "__main__":
    main()
