#!/usr/bin/env python3
"""
evaluate.py — оценка модели YOLOv8, сохранение метрик и весов.

Считает precision, recall, mAP@0.5, mAP@0.5:0.95 на val/test,
сохраняет metrics.json, графики (confusion matrix, PR-кривая),
копирует best.pt в backend/models/.

Использование:
    python evaluate.py [--weights WEIGHTS] [--data DATA_YAML]
                       [--split val|test] [--conf 0.25] [--iou 0.45]
"""

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any


def evaluate_model(
    weights: Path,
    data_yaml: Path,
    split: str,
    conf: float,
    iou: float,
    imgsz: int,
    device: str,
    project: Path,
) -> dict[str, Any]:
    """
    Запускает оценку модели на указанном сплите.

    Args:
        weights: путь к файлу весов (.pt)
        data_yaml: путь к data.yaml
        split: сплит для оценки ('val' или 'test')
        conf: порог уверенности
        iou: порог IoU
        imgsz: размер входного изображения
        device: устройство
        project: директория для сохранения результатов

    Returns:
        Словарь с метриками
    """
    from ultralytics import YOLO

    print("=" * 60)
    print(f"ОЦЕНКА МОДЕЛИ ({split})")
    print("=" * 60)
    print(f"  Веса:    {weights}")
    print(f"  Данные:  {data_yaml}")
    print(f"  Сплит:   {split}")
    print(f"  conf:    {conf}")
    print(f"  iou:     {iou}")

    model = YOLO(str(weights))

    start = time.time()
    metrics = model.val(
        data=str(data_yaml),
        split=split,
        conf=conf,
        iou=iou,
        imgsz=imgsz,
        device=device,
        project=str(project),
        name=f"eval_{split}",
        exist_ok=True,
        plots=True,
        verbose=True,
        save_json=True,
    )
    elapsed = time.time() - start

    # Извлекаем числовые метрики
    results: dict[str, Any] = {
        "split": split,
        "weights": str(weights),
        "data_yaml": str(data_yaml),
        "eval_time_sec": round(elapsed, 2),
        "conf_threshold": conf,
        "iou_threshold": iou,
    }

    # Основные метрики детекции
    try:
        box = metrics.box
        results["precision"] = round(float(box.mp), 4)
        results["recall"] = round(float(box.mr), 4)
        results["mAP50"] = round(float(box.map50), 4)
        results["mAP50_95"] = round(float(box.map), 4)
        fit_val = getattr(metrics, "fitness", None)
        if callable(fit_val):
            fit_val = fit_val()
        results["fitness"] = round(float(fit_val), 4) if fit_val is not None else "N/A"

        # Метрики по классам
        if hasattr(box, "ap_class_index") and box.ap_class_index is not None:
            class_metrics = {}
            for i, class_idx in enumerate(box.ap_class_index):
                class_name = model.names.get(int(class_idx), f"class_{class_idx}")
                class_metrics[class_name] = {
                    "class_id": int(class_idx),
                    "ap50": round(float(box.ap50[i]), 4) if hasattr(box, "ap50") and len(box.ap50) > i else None,
                    "ap50_95": round(float(box.ap[i]), 4) if hasattr(box, "ap") and len(box.ap) > i else None,
                }
            results["per_class"] = class_metrics

    except Exception as e:
        print(f"⚠ Не удалось извлечь некоторые метрики: {e}")
        results["error"] = str(e)

    return results


def save_metrics(metrics: dict[str, Any], output_path: Path) -> None:
    """
    Сохраняет метрики в JSON-файл.

    Args:
        metrics: словарь с метриками
        output_path: путь для сохранения
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"✓ Метрики сохранены: {output_path}")


def print_metrics_table(metrics: dict[str, Any]) -> None:
    """Выводит таблицу метрик в консоль."""
    print()
    print("=" * 60)
    print("РЕЗУЛЬТАТЫ ОЦЕНКИ")
    print("=" * 60)
    print(f"  Precision:       {metrics.get('precision', 'N/A'):.4f}")
    print(f"  Recall:          {metrics.get('recall', 'N/A'):.4f}")
    print(f"  mAP@0.5:         {metrics.get('mAP50', 'N/A'):.4f}")
    print(f"  mAP@0.5:0.95:    {metrics.get('mAP50_95', 'N/A'):.4f}")
    fitness = metrics.get("fitness", "N/A")
    if isinstance(fitness, float):
        print(f"  Fitness:         {fitness:.4f}")
    else:
        print(f"  Fitness:         {fitness}")
    print(f"  Время оценки:    {metrics.get('eval_time_sec', 'N/A'):.1f} с")

    if "per_class" in metrics:
        per_class = metrics["per_class"]
        top_n = list(per_class.items())[:10]
        if top_n:
            print(f"\n  TOP-10 классов по AP@0.5:")
            for cls_name, vals in sorted(
                top_n, key=lambda x: x[1].get("ap50") or 0, reverse=True
            ):
                ap50 = vals.get("ap50", "N/A")
                print(f"    {cls_name:<20} AP@0.5: {ap50}")


def main() -> None:
    """Точка входа: разбор аргументов и запуск оценки."""
    parser = argparse.ArgumentParser(
        description="Оценка YOLOv8 модели и сохранение метрик"
    )
    parser.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="Путь к весам .pt (по умолчанию: ml/runs/train/weights/best.pt)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(__file__).parent / "data.yaml",
        help="Путь к data.yaml",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test", "train"],
        help="Сплит для оценки",
    )
    parser.add_argument("--conf", type=float, default=0.25, help="Порог уверенности")
    parser.add_argument("--iou", type=float, default=0.45, help="Порог IoU для NMS")
    parser.add_argument("--imgsz", type=int, default=640, help="Размер изображения")
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Устройство: cuda/mps/cpu",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(__file__).parent / "runs",
        help="Директория для результатов",
    )
    parser.add_argument(
        "--metrics-out",
        type=Path,
        default=Path(__file__).parent / "metrics.json",
        help="Путь для сохранения metrics.json",
    )
    parser.add_argument(
        "--dest-weights",
        type=Path,
        default=Path(__file__).parent.parent / "backend" / "models" / "best.pt",
        help="Путь для копирования best.pt в backend",
    )
    args = parser.parse_args()

    # Определяем путь к весам
    weights = args.weights
    if weights is None:
        default_weights = Path(__file__).parent / "runs" / "train" / "weights" / "best.pt"
        if default_weights.exists():
            weights = default_weights
        else:
            # Пробуем backend/models/best.pt
            backend_weights = Path(__file__).parent.parent / "backend" / "models" / "best.pt"
            if backend_weights.exists():
                weights = backend_weights
            else:
                print("✗ Веса не найдены. Сначала запустите: python train.py")
                raise SystemExit(1)

    print(f"Используем веса: {weights}")

    # Проверяем data.yaml
    if not args.data.exists():
        print(f"✗ data.yaml не найден: {args.data}")
        raise SystemExit(1)

    # Оцениваем модель
    metrics = evaluate_model(
        weights=weights,
        data_yaml=args.data,
        split=args.split,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
    )

    # Выводим результаты
    print_metrics_table(metrics)

    # Сохраняем metrics.json
    save_metrics(metrics, args.metrics_out)

    # Копируем best.pt в backend
    if weights.exists():
        args.dest_weights.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(weights, args.dest_weights)
        print(f"✓ best.pt скопирован: {args.dest_weights}")

    print()
    print("✓ Оценка завершена")


if __name__ == "__main__":
    main()
