#!/usr/bin/env python3
"""
train.py — дообучение YOLOv8 на датасете COCO128.

Автоматически определяет устройство (cuda/mps/cpu) и подбирает
гиперпараметры. На CPU выполняет быстрый прогон (15 эпох, imgsz=640, batch=4).

Использование:
    python train.py [--data DATA_YAML] [--epochs N] [--imgsz SIZE]
                    [--batch N] [--device DEVICE] [--seed N] [--project DIR]
"""

import argparse
import shutil
import time
from pathlib import Path


def detect_device() -> str:
    """
    Определяет доступное вычислительное устройство.

    Returns:
        Строка устройства: 'cuda', 'mps' или 'cpu'
    """
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            gpu_name = torch.cuda.get_device_name(0)
            vram = torch.cuda.get_device_properties(0).total_memory / 1e9
            print(f"✓ Устройство: GPU — {gpu_name} ({vram:.1f} ГБ VRAM)")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
            print("✓ Устройство: Apple MPS")
        else:
            device = "cpu"
            import os
            cpu_count = os.cpu_count() or 1
            print(f"✓ Устройство: CPU ({cpu_count} ядер)")
    except ImportError:
        device = "cpu"
        print("⚠ torch не найден, используем CPU")

    return device


def get_hyperparams(device: str, user_epochs: int | None, user_imgsz: int | None,
                    user_batch: int | None) -> dict:
    """
    Подбирает гиперпараметры в зависимости от устройства.

    Args:
        device: строка устройства ('cuda', 'mps', 'cpu')
        user_epochs: пользовательское число эпох (None = авто)
        user_imgsz: пользовательский размер изображения (None = авто)
        user_batch: пользовательский размер батча (None = авто)

    Returns:
        Словарь гиперпараметров
    """
    if device == "cuda":
        defaults = {"model": "yolov8s.pt", "epochs": 50, "imgsz": 640, "batch": 16, "patience": 10}
    elif device == "mps":
        defaults = {"model": "yolov8s.pt", "epochs": 30, "imgsz": 640, "batch": 8, "patience": 7}
    else:  # cpu
        defaults = {"model": "yolov8n.pt", "epochs": 15, "imgsz": 640, "batch": 4, "patience": 5}

    # Пользовательские значения переопределяют дефолты
    if user_epochs is not None:
        defaults["epochs"] = user_epochs
    if user_imgsz is not None:
        defaults["imgsz"] = user_imgsz
    if user_batch is not None:
        defaults["batch"] = user_batch

    return defaults


def train(
    data_yaml: Path,
    device: str,
    epochs: int,
    imgsz: int,
    batch: int,
    patience: int,
    seed: int,
    project: Path,
    model_name: str,
    max_det: int = 300,
) -> Path:
    """
    Запускает дообучение YOLOv8.

    Args:
        data_yaml: путь к data.yaml
        device: устройство ('cuda', 'mps', 'cpu')
        epochs: число эпох
        imgsz: размер входного изображения
        batch: размер батча
        patience: число эпох без улучшения для early stopping
        seed: зерно случайности
        project: директория для сохранения результатов
        model_name: имя предобученной модели
        max_det: максимальное число детекций на изображение

    Returns:
        Путь к директории с результатами обучения
    """
    from ultralytics import YOLO

    print()
    print("=" * 60)
    print("ЗАПУСК ОБУЧЕНИЯ YOLOv8")
    print("=" * 60)
    print(f"  Модель:      {model_name}")
    print(f"  Устройство:  {device}")
    print(f"  Данные:      {data_yaml}")
    print(f"  Эпохи:       {epochs}")
    print(f"  imgsz:       {imgsz}")
    print(f"  batch:       {batch}")
    print(f"  patience:    {patience}")
    print(f"  max_det:     {max_det}")
    print(f"  seed:        {seed}")
    print(f"  Результаты:  {project}")
    print("=" * 60)

    model = YOLO(model_name)

    start = time.time()
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        patience=patience,
        seed=seed,
        device=device,
        project=str(project),
        name="train",
        exist_ok=True,
        max_det=max_det,
        # Аугментации
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
        # Воспроизводимость
        deterministic=True,
        # Логирование
        verbose=True,
        plots=True,
    )
    elapsed = time.time() - start

    print()
    print(f"✓ Обучение завершено за {elapsed / 60:.1f} мин")

    # Путь к результатам
    run_dir = project / "train"
    return run_dir


def copy_best_weights(run_dir: Path, dest: Path) -> None:
    """
    Копирует лучшие веса в директорию backend/models/.

    Args:
        run_dir: директория с результатами обучения
        dest: путь назначения для best.pt
    """
    best_pt = run_dir / "weights" / "best.pt"
    if best_pt.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_pt, dest)
        print(f"✓ Лучшие веса скопированы: {dest}")
    else:
        print(f"⚠ best.pt не найден: {best_pt}")
        # Пробуем last.pt
        last_pt = run_dir / "weights" / "last.pt"
        if last_pt.exists():
            shutil.copy2(last_pt, dest)
            print(f"✓ Используем last.pt: {dest}")


def main() -> None:
    """Точка входа: разбор аргументов CLI и запуск обучения."""
    parser = argparse.ArgumentParser(
        description="Дообучение YOLOv8 на датасете COCO128 для retail-CV"
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data.yaml",
        help="Путь к data.yaml (по умолчанию: ml/data.yaml)",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Число эпох")
    parser.add_argument("--imgsz", type=int, default=None, help="Размер входного изображения")
    parser.add_argument("--batch", type=int, default=None, help="Размер батча")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Устройство: cuda/mps/cpu (по умолчанию: авто)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed для воспроизводимости")
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(__file__).parent / "runs",
        help="Директория для результатов",
    )
    parser.add_argument(
        "--dest-weights",
        type=Path,
        default=Path(__file__).parent.parent / "backend" / "models" / "best.pt",
        help="Путь для копирования best.pt в backend",
    )
    parser.add_argument(
        "--max-det",
        type=int,
        default=300,
        help="Максимальное число детекций на изображение",
    )
    args = parser.parse_args()

    # Определяем устройство
    device = args.device if args.device else detect_device()

    # Подбираем гиперпараметры
    params = get_hyperparams(device, args.epochs, args.imgsz, args.batch)

    # Проверяем data.yaml
    if not args.data.exists():
        print(f"✗ data.yaml не найден: {args.data}")
        print("Сначала запустите: python prepare_dataset.py")
        raise SystemExit(1)

    # Обучение
    run_dir = train(
        data_yaml=args.data,
        device=device,
        epochs=params["epochs"],
        imgsz=params["imgsz"],
        batch=params["batch"],
        patience=params["patience"],
        seed=args.seed,
        project=args.project,
        model_name=params["model"],
        max_det=args.max_det,
    )

    # Копируем лучшие веса в backend
    copy_best_weights(run_dir, args.dest_weights)

    print()
    print("Следующий шаг: python evaluate.py")


if __name__ == "__main__":
    main()
