"""
schemas.py — Pydantic-модели для запросов и ответов API.
"""

from pydantic import BaseModel, Field


class BBox(BaseModel):
    """Ограничивающий прямоугольник в пикселях исходного изображения."""

    x_min: float = Field(..., description="Левая граница (пиксели)")
    y_min: float = Field(..., description="Верхняя граница (пиксели)")
    x_max: float = Field(..., description="Правая граница (пиксели)")
    y_max: float = Field(..., description="Нижняя граница (пиксели)")


class BBoxNormalized(BaseModel):
    """Нормализованный ограничивающий прямоугольник [0, 1]."""

    x_min: float = Field(..., ge=0.0, le=1.0, description="Левая граница (нормализованная)")
    y_min: float = Field(..., ge=0.0, le=1.0, description="Верхняя граница (нормализованная)")
    x_max: float = Field(..., ge=0.0, le=1.0, description="Правая граница (нормализованная)")
    y_max: float = Field(..., ge=0.0, le=1.0, description="Нижняя граница (нормализованная)")


class Detection(BaseModel):
    """Одна детекция объекта."""

    class_id: int = Field(..., description="Числовой идентификатор класса")
    class_name: str = Field(..., description="Имя класса (например, 'bottle')")
    confidence: float = Field(..., ge=0.0, le=1.0, description="Уверенность [0, 1]")
    confidence_percent: float = Field(..., ge=0.0, le=100.0, description="Уверенность в процентах")
    bbox: BBox = Field(..., description="Bbox в пикселях исходного изображения")
    bbox_normalized: BBoxNormalized = Field(..., description="Нормализованный bbox [0, 1]")


class ImageInfo(BaseModel):
    """Информация об исходном изображении."""

    width: int = Field(..., description="Ширина изображения (пиксели)")
    height: int = Field(..., description="Высота изображения (пиксели)")


class PredictResponse(BaseModel):
    """Ответ эндпоинта POST /api/v1/predict."""

    image: ImageInfo
    inference_time_ms: float = Field(..., description="Время инференса (мс)")
    count: int = Field(..., description="Число найденных объектов")
    detections: list[Detection] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Ответ эндпоинта GET /api/v1/health."""

    status: str = Field(..., description="Статус сервиса: 'ok' или 'error'")
    model_loaded: bool = Field(..., description="Модель загружена")
    model_path: str = Field(..., description="Путь к файлу весов")
    num_classes: int = Field(..., description="Число классов модели")
    class_names_sample: list[str] = Field(
        default_factory=list,
        description="Первые 10 классов модели",
    )


class ClassesResponse(BaseModel):
    """Ответ эндпоинта GET /api/v1/classes."""

    num_classes: int
    classes: dict[int, str] = Field(..., description="Словарь {class_id: class_name}")


class ErrorResponse(BaseModel):
    """Единый формат ошибки API."""

    error: str = Field(..., description="Тип ошибки")
    detail: str = Field(..., description="Подробное описание ошибки")
    status_code: int = Field(..., description="HTTP-код ошибки")
