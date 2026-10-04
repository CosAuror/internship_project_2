"""
inference.py — обёртка над YOLOv8 для инференса.

Загружает модель один раз при старте и предоставляет метод predict().
"""

import io
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


class YOLOInference:
    """
    Обёртка над YOLOv8 для детекции объектов.

    Загружает модель один раз и кэширует её для повторного использования.
    """

    def __init__(self, model_path: Path | str) -> None:
        """
        Инициализирует модель из файла весов.

        Args:
            model_path: путь к .pt файлу весов

        Raises:
            FileNotFoundError: если файл весов не найден
            RuntimeError: если модель не удалось загрузить
        """
        from ultralytics import YOLO

        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Файл весов не найден: {model_path}")

        try:
            self._model = YOLO(str(model_path))
            self._model_path = model_path
            # Прогрев: один cold-start forward pass
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self._model(dummy, verbose=False)
        except Exception as e:
            raise RuntimeError(f"Не удалось загрузить модель {model_path}: {e}") from e

    @property
    def names(self) -> dict[int, str]:
        """Словарь {class_id: class_name} из модели."""
        return self._model.names  # type: ignore[return-value]

    @property
    def num_classes(self) -> int:
        """Число классов модели."""
        return len(self._model.names)

    @property
    def model_path(self) -> Path:
        """Путь к загруженным весам."""
        return self._model_path

    def predict(
        self,
        image_bytes: bytes,
        conf: float = 0.25,
        iou: float = 0.45,
        max_det: int = 300,
    ) -> dict[str, Any]:
        """
        Запускает детекцию на изображении.

        Применяет EXIF-коррекцию ориентации перед инференсом.

        Args:
            image_bytes: байты изображения (jpg/png/webp)
            conf: порог уверенности (0.01–1.0)
            iou: порог IoU для NMS
            max_det: максимальное число детекций

        Returns:
            Словарь с ключами:
                - width (int): ширина исходного изображения
                - height (int): высота исходного изображения
                - inference_time_ms (float): время инференса в мс
                - detections (list[dict]): список детекций

        Raises:
            ValueError: если не удалось декодировать изображение
        """
        # Декодируем изображение с EXIF-коррекцией
        try:
            pil_image = Image.open(io.BytesIO(image_bytes))
            pil_image = ImageOps.exif_transpose(pil_image)
            if pil_image.mode != "RGB":
                pil_image = pil_image.convert("RGB")
        except Exception as e:
            raise ValueError(f"Не удалось декодировать изображение: {e}") from e

        orig_width, orig_height = pil_image.size
        img_array = np.array(pil_image)

        # Запуск инференса
        t0 = time.perf_counter()
        results = self._model(
            img_array,
            conf=conf,
            iou=iou,
            max_det=max_det,
            verbose=False,
        )
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        # Разбираем результаты
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            boxes = result.boxes
            for i in range(len(boxes)):
                # Координаты bbox в пикселях
                xyxy = boxes.xyxy[i].cpu().numpy()
                x_min, y_min, x_max, y_max = (
                    float(xyxy[0]),
                    float(xyxy[1]),
                    float(xyxy[2]),
                    float(xyxy[3]),
                )

                confidence = float(boxes.conf[i].cpu().numpy())
                class_id = int(boxes.cls[i].cpu().numpy())
                class_name = self._model.names.get(class_id, f"class_{class_id}")

                detections.append(
                    {
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(confidence, 4),
                        "confidence_percent": round(confidence * 100, 2),
                        "bbox": {
                            "x_min": round(x_min, 2),
                            "y_min": round(y_min, 2),
                            "x_max": round(x_max, 2),
                            "y_max": round(y_max, 2),
                        },
                        "bbox_normalized": {
                            "x_min": round(x_min / orig_width, 4),
                            "y_min": round(y_min / orig_height, 4),
                            "x_max": round(x_max / orig_width, 4),
                            "y_max": round(y_max / orig_height, 4),
                        },
                    }
                )

        return {
            "width": orig_width,
            "height": orig_height,
            "inference_time_ms": round(inference_time_ms, 2),
            "detections": detections,
        }
