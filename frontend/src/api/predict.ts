/**
 * predict.ts — API-клиент для эндпоинта POST /api/v1/predict
 */

import type { PredictResponse } from "../types/api";

const API_URL = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

/**
 * Параметры запроса инференса
 */
export interface PredictParams {
  file: File;
  conf?: number;
  iou?: number;
}

/**
 * Отправляет изображение на бэкенд и получает детекции.
 *
 * @param params - параметры запроса
 * @returns результат детекции
 * @throws Error с человекочитаемым сообщением
 */
export async function predict(params: PredictParams): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append("file", params.file);
  if (params.conf !== undefined) {
    formData.append("conf", String(params.conf));
  }
  if (params.iou !== undefined) {
    formData.append("iou", String(params.iou));
  }

  const response = await fetch(`${API_URL}/api/v1/predict`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let errorMessage = `HTTP ${response.status}`;
    try {
      const errorBody = await response.json();
      errorMessage = errorBody.detail ?? errorBody.error ?? errorMessage;
    } catch {
      // игнорируем ошибку парсинга
    }
    throw new Error(errorMessage);
  }

  return (await response.json()) as PredictResponse;
}

/**
 * Проверяет статус сервиса
 */
export async function fetchHealth(): Promise<{ status: string; model_loaded: boolean }> {
  const response = await fetch(`${API_URL}/api/v1/health`);
  return response.json();
}
