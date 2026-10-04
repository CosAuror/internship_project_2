"""
test_api.py — тесты FastAPI-приложения через TestClient.

Тесты охватывают:
    - успешный инференс на корректном изображении
    - пустой результат при высоком пороге уверенности
    - невалидный файл (текстовый)
    - файл превышающий 10 МБ
    - граничные значения conf
    - эндпоинты /health и /classes
"""

import io
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Добавляем backend в путь
sys.path.insert(0, str(Path(__file__).parent.parent))


def create_test_image(width: int = 640, height: int = 480, format: str = "JPEG") -> bytes:
    """
    Создаёт тестовое изображение в памяти.

    Args:
        width: ширина изображения
        height: высота изображения
        format: формат (JPEG, PNG, WEBP)

    Returns:
        Байты изображения
    """
    img = Image.new("RGB", (width, height), color=(100, 150, 200))
    buf = io.BytesIO()
    img.save(buf, format=format)
    buf.seek(0)
    return buf.read()


# ─────────────────────────────────────────────────────────────
# Фикстуры
# ─────────────────────────────────────────────────────────────

@pytest.fixture
def mock_model():
    """Мок YOLOInference, возвращающий одну детекцию."""
    model = MagicMock()
    model.num_classes = 80
    model.model_path = Path("models/best.pt")
    model.names = {
        0: "person", 39: "bottle", 41: "cup",
        46: "banana", 47: "apple",
    }
    model.predict.return_value = {
        "width": 640,
        "height": 480,
        "inference_time_ms": 42.0,
        "detections": [
            {
                "class_id": 39,
                "class_name": "bottle",
                "confidence": 0.85,
                "confidence_percent": 85.0,
                "bbox": {"x_min": 100.0, "y_min": 80.0, "x_max": 200.0, "y_max": 300.0},
                "bbox_normalized": {
                    "x_min": 0.156,
                    "y_min": 0.167,
                    "x_max": 0.312,
                    "y_max": 0.625,
                },
            }
        ],
    }
    return model


@pytest.fixture
def mock_model_empty():
    """Мок YOLOInference, возвращающий пустой результат (нет детекций)."""
    model = MagicMock()
    model.num_classes = 80
    model.model_path = Path("models/best.pt")
    model.names = {0: "person", 39: "bottle"}
    model.predict.return_value = {
        "width": 640,
        "height": 480,
        "inference_time_ms": 10.0,
        "detections": [],
    }
    return model


@pytest.fixture
def client(mock_model):
    """TestClient с замоканной моделью."""
    # Импортируем после добавления в sys.path
    from app.main import app, get_model
    import app.main as main_module

    main_module._model = mock_model

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    main_module._model = None


@pytest.fixture
def client_empty(mock_model_empty):
    """TestClient с моделью, дающей пустой результат."""
    from app.main import app
    import app.main as main_module

    main_module._model = mock_model_empty

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c

    main_module._model = None


@pytest.fixture
def client_no_model():
    """TestClient без загруженной модели."""
    from app.main import app
    import app.main as main_module

    main_module._model = None

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ─────────────────────────────────────────────────────────────
# Тесты /api/v1/predict
# ─────────────────────────────────────────────────────────────

class TestPredict:
    """Тесты эндпоинта POST /api/v1/predict."""

    def test_success_jpeg(self, client):
        """Успешный инференс: корректное JPEG-изображение."""
        img_bytes = create_test_image(format="JPEG")
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "0.25", "iou": "0.45"},
        )
        assert response.status_code == 200
        body = response.json()

        assert "image" in body
        assert body["image"]["width"] == 640
        assert body["image"]["height"] == 480
        assert "inference_time_ms" in body
        assert body["count"] == 1
        assert len(body["detections"]) == 1

        det = body["detections"][0]
        assert det["class_name"] == "bottle"
        assert det["class_id"] == 39
        assert 0.0 <= det["confidence"] <= 1.0
        assert det["confidence_percent"] == pytest.approx(85.0)
        assert "bbox" in det
        assert "bbox_normalized" in det

    def test_success_png(self, client):
        """Успешный инференс: корректное PNG-изображение."""
        img_bytes = create_test_image(format="PNG")
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.png", img_bytes, "image/png")},
        )
        assert response.status_code == 200
        assert response.json()["count"] == 1

    def test_empty_result_high_conf(self, client_empty):
        """Пустой результат при очень высоком пороге уверенности."""
        img_bytes = create_test_image()
        response = client_empty.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "0.99"},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 0
        assert body["detections"] == []

    def test_invalid_file_type_txt(self, client):
        """Ошибка 415 при загрузке текстового файла."""
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.txt", b"hello world", "text/plain")},
        )
        assert response.status_code == 415
        body = response.json()
        assert body["error"] == "UnsupportedMediaType"
        assert body["status_code"] == 415

    def test_file_too_large(self, client):
        """Ошибка 413 при файле больше 10 МБ."""
        large_data = b"x" * (11 * 1024 * 1024)  # 11 МБ
        response = client.post(
            "/api/v1/predict",
            files={"file": ("large.jpg", large_data, "image/jpeg")},
        )
        assert response.status_code == 413
        body = response.json()
        assert body["error"] == "FileTooLarge"
        assert body["status_code"] == 413

    def test_corrupt_image(self, client, mock_model):
        """Ошибка 400 при повреждённом изображении."""
        from app.inference import YOLOInference
        mock_model.predict.side_effect = ValueError("Не удалось декодировать изображение")

        response = client.post(
            "/api/v1/predict",
            files={"file": ("broken.jpg", b"not_an_image", "image/jpeg")},
        )
        assert response.status_code == 400
        body = response.json()
        assert body["error"] == "InvalidImage"

    def test_conf_minimum_boundary(self, client):
        """Граничное значение conf = 0.01 принимается корректно."""
        img_bytes = create_test_image()
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "0.01"},
        )
        assert response.status_code == 200

    def test_conf_maximum_boundary(self, client):
        """Граничное значение conf = 1.0 принимается корректно."""
        img_bytes = create_test_image()
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "1.0"},
        )
        assert response.status_code == 200

    def test_conf_below_minimum_rejected(self, client):
        """conf = 0.0 должен быть отклонён (ниже минимума 0.01)."""
        img_bytes = create_test_image()
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "0.0"},
        )
        assert response.status_code == 422

    def test_conf_above_maximum_rejected(self, client):
        """conf > 1.0 должен быть отклонён."""
        img_bytes = create_test_image()
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"conf": "1.5"},
        )
        assert response.status_code == 422

    def test_no_model_returns_503(self, client_no_model):
        """503 когда модель не загружена."""
        img_bytes = create_test_image()
        response = client_no_model.post(
            "/api/v1/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
        )
        assert response.status_code == 503

    def test_empty_file_returns_400(self, client):
        """400 при пустом файле."""
        response = client.post(
            "/api/v1/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        assert response.status_code == 400


# ─────────────────────────────────────────────────────────────
# Тесты /api/v1/health
# ─────────────────────────────────────────────────────────────

class TestHealth:
    """Тесты эндпоинта GET /api/v1/health."""

    def test_health_with_model(self, client):
        """Health возвращает статус ok при загруженной модели."""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["num_classes"] == 80

    def test_health_without_model(self, client_no_model):
        """Health возвращает статус error при отсутствии модели."""
        response = client_no_model.get("/api/v1/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "error"
        assert body["model_loaded"] is False


# ─────────────────────────────────────────────────────────────
# Тесты /api/v1/classes
# ─────────────────────────────────────────────────────────────

class TestClasses:
    """Тесты эндпоинта GET /api/v1/classes."""

    def test_classes_returns_dict(self, client):
        """Classes возвращает словарь классов."""
        response = client.get("/api/v1/classes")
        assert response.status_code == 200
        body = response.json()
        assert "num_classes" in body
        assert "classes" in body
        assert body["num_classes"] == 80

    def test_classes_without_model_returns_503(self, client_no_model):
        """503 при запросе классов без загруженной модели."""
        response = client_no_model.get("/api/v1/classes")
        assert response.status_code == 503
