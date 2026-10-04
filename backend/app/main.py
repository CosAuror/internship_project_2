"""
main.py — FastAPI-приложение для инференса YOLOv8.

Эндпоинты:
    POST /api/v1/predict  — детекция объектов на изображении
    GET  /api/v1/health   — статус сервиса
    GET  /api/v1/classes  — список классов модели
    GET  /docs            — Swagger UI
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, AsyncGenerator

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .config import Settings, get_settings
from .inference import YOLOInference
from .schemas import (
    ClassesResponse,
    ErrorResponse,
    HealthResponse,
    PredictResponse,
)

# ─────────────────────────────────────────────────────────────
# Логирование
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("retail_cv")

# Глобальный объект модели (заполняется в lifespan)
_model: YOLOInference | None = None

ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


# ─────────────────────────────────────────────────────────────
# Lifespan: загрузка модели при старте
# ─────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Загружает модель при старте и освобождает ресурсы при остановке."""
    global _model
    settings = get_settings()
    model_path = settings.model_path_resolved

    logger.info(f"Загружаем модель: {model_path}")
    try:
        _model = YOLOInference(model_path)
        logger.info(
            f"Модель загружена: {_model.num_classes} классов, путь={model_path}"
        )
    except FileNotFoundError as e:
        logger.error(f"Файл весов не найден: {e}")
        logger.warning("API запущен БЕЗ модели — /predict будет возвращать 503")
    except Exception as e:
        logger.error(f"Ошибка загрузки модели: {e}")

    yield

    # Очистка при остановке
    _model = None
    logger.info("Модель выгружена")


# ─────────────────────────────────────────────────────────────
# Приложение
# ─────────────────────────────────────────────────────────────
app = FastAPI(
    title="Retail CV — Инференс YOLOv8",
    description=(
        "API для детекции объектов на полках магазинов. "
        "Загрузите изображение, получите bounding boxes с классами и уверенностью."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
settings_instance = get_settings()
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings_instance.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────────────────────────────────────────
# Middleware: логирование запросов
# ─────────────────────────────────────────────────────────────
@app.middleware("http")
async def log_requests(request: Request, call_next: Any) -> Any:
    """Логирует каждый запрос с временем выполнения."""
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    logger.info(
        f"{request.method} {request.url.path} "
        f"→ {response.status_code} ({elapsed_ms:.1f} мс)"
    )
    return response


# ─────────────────────────────────────────────────────────────
# Обработчики ошибок
# ─────────────────────────────────────────────────────────────
def make_error(status_code: int, error: str, detail: str) -> JSONResponse:
    """Формирует единообразный JSON-ответ с ошибкой."""
    return JSONResponse(
        status_code=status_code,
        content=ErrorResponse(
            error=error,
            detail=detail,
            status_code=status_code,
        ).model_dump(),
    )


# ─────────────────────────────────────────────────────────────
# Зависимости
# ─────────────────────────────────────────────────────────────
def get_model() -> YOLOInference:
    """Возвращает загруженную модель или поднимает 503."""
    if _model is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена. Проверьте путь MODEL_PATH и перезапустите сервис.",
        )
    return _model


# ─────────────────────────────────────────────────────────────
# Эндпоинты
# ─────────────────────────────────────────────────────────────
@app.post(
    "/api/v1/predict",
    response_model=PredictResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Битое изображение"},
        413: {"model": ErrorResponse, "description": "Файл превышает 10 МБ"},
        415: {"model": ErrorResponse, "description": "Неверный тип файла"},
        422: {"model": ErrorResponse, "description": "Некорректные параметры"},
        503: {"description": "Модель не загружена"},
    },
    summary="Детекция объектов на изображении",
    description=(
        "Принимает изображение (jpg/png/webp) и возвращает список детекций "
        "с bounding boxes, классами и уверенностью."
    ),
)
async def predict(
    file: Annotated[UploadFile, File(description="Изображение (jpg/png/webp, до 10 МБ)")],
    conf: Annotated[
        float,
        Form(ge=0.01, le=1.0, description="Порог уверенности (по умолчанию 0.25)"),
    ] = 0.25,
    iou: Annotated[
        float,
        Form(ge=0.01, le=1.0, description="Порог IoU (по умолчанию 0.45)"),
    ] = 0.45,
    model: YOLOInference = Depends(get_model),
    settings: Settings = Depends(get_settings),
) -> PredictResponse:
    """
    POST /api/v1/predict — запуск инференса на загруженном изображении.

    Args:
        file: загруженный файл изображения
        conf: порог уверенности (0.01–1.0)
        iou: порог IoU для NMS (0.01–1.0)
        model: загруженная YOLO-модель
        settings: настройки приложения

    Returns:
        PredictResponse с детекциями

    Raises:
        HTTPException 415: если тип файла не поддерживается
        HTTPException 413: если файл слишком большой
        HTTPException 400: если изображение повреждено
    """
    # Проверка типа файла
    content_type = (file.content_type or "").lower()
    filename = file.filename or ""
    ext = "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

    if content_type not in ALLOWED_CONTENT_TYPES and ext not in ALLOWED_EXTENSIONS:
        return make_error(  # type: ignore[return-value]
            415,
            "UnsupportedMediaType",
            f"Неверный тип файла: {content_type}. Поддерживаются: jpg, png, webp.",
        )

    # Читаем файл
    contents = await file.read()

    # Проверка размера
    if len(contents) > settings.max_file_size_bytes:
        size_mb = len(contents) / 1024 / 1024
        return make_error(  # type: ignore[return-value]
            413,
            "FileTooLarge",
            f"Файл слишком большой: {size_mb:.1f} МБ. Максимум: {settings.max_file_size_mb} МБ.",
        )

    if len(contents) == 0:
        return make_error(  # type: ignore[return-value]
            400,
            "EmptyFile",
            "Файл пустой.",
        )

    # Инференс
    try:
        result = model.predict(contents, conf=conf, iou=iou)
    except ValueError as e:
        return make_error(400, "InvalidImage", str(e))  # type: ignore[return-value]
    except Exception as e:
        logger.error(f"Ошибка инференса: {e}")
        raise HTTPException(status_code=500, detail=f"Внутренняя ошибка инференса: {e}")

    # Формируем ответ
    from .schemas import BBox, BBoxNormalized, Detection, ImageInfo

    detections = [
        Detection(
            class_id=d["class_id"],
            class_name=d["class_name"],
            confidence=d["confidence"],
            confidence_percent=d["confidence_percent"],
            bbox=BBox(**d["bbox"]),
            bbox_normalized=BBoxNormalized(**d["bbox_normalized"]),
        )
        for d in result["detections"]
    ]

    return PredictResponse(
        image=ImageInfo(width=result["width"], height=result["height"]),
        inference_time_ms=result["inference_time_ms"],
        count=len(detections),
        detections=detections,
    )


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    summary="Статус сервиса",
)
async def health() -> HealthResponse:
    """
    GET /api/v1/health — проверка состояния сервиса.

    Returns:
        HealthResponse с информацией о модели
    """
    model_obj = _model
    if model_obj is None:
        return HealthResponse(
            status="error",
            model_loaded=False,
            model_path=get_settings().model_path,
            num_classes=0,
            class_names_sample=[],
        )

    names = model_obj.names
    sample = [names[i] for i in sorted(names.keys())[:10]]

    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_path=str(model_obj.model_path),
        num_classes=model_obj.num_classes,
        class_names_sample=sample,
    )


@app.get(
    "/api/v1/classes",
    response_model=ClassesResponse,
    summary="Список классов модели",
)
async def classes(model: YOLOInference = Depends(get_model)) -> ClassesResponse:
    """
    GET /api/v1/classes — возвращает все классы загруженной модели.

    Returns:
        ClassesResponse со словарём {class_id: class_name}
    """
    return ClassesResponse(
        num_classes=model.num_classes,
        classes=model.names,
    )


@app.get("/", include_in_schema=False)
async def root() -> dict[str, str]:
    """Корневой эндпоинт — редирект на документацию."""
    return {"message": "Retail CV API. Документация: /docs"}
