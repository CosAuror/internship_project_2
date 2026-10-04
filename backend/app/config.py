"""
config.py — конфигурация приложения через переменные окружения.

Все параметры читаются из .env файла или переменных окружения.
"""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Настройки приложения."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )

    # Путь к файлу весов модели
    model_path: str = "models/best.pt"

    # Пороги по умолчанию
    default_conf: float = 0.25
    default_iou: float = 0.45

    # Ограничение на размер файла (в байтах)
    max_file_size_mb: float = 10.0

    # CORS: разрешённые источники (через запятую)
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://localhost:80"

    # Хост и порт для запуска (используются в README)
    host: str = "0.0.0.0"
    port: int = 8000


    @property
    def max_file_size_bytes(self) -> int:
        """Максимальный размер файла в байтах."""
        return int(self.max_file_size_mb * 1024 * 1024)

    @property
    def cors_origins_list(self) -> list[str]:
        """Список разрешённых источников CORS."""
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def model_path_resolved(self) -> Path:
        """Путь к модели как объект Path."""
        return Path(self.model_path)


@lru_cache()
def get_settings() -> Settings:
    """
    Возвращает закэшированный экземпляр настроек.

    Returns:
        Объект Settings с загруженными переменными окружения
    """
    return Settings()
