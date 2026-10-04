import React, { useCallback, useEffect, useRef, useState } from "react";
import type { Detection, PredictResponse } from "../types/api";
import { downloadBlob, getClassColor } from "../utils";

interface ImageCanvasProps {
  imageUrl: string;
  result: PredictResponse;
  highlightedIdx: number | null;
  onDetectionClick: (idx: number) => void;
}

/**
 * ImageCanvas — отображает изображение с bbox-оверлеем на canvas.
 * Корректно масштабируется при изменении размера окна.
 */
export const ImageCanvas: React.FC<ImageCanvasProps> = ({
  imageUrl,
  result,
  highlightedIdx,
  onDetectionClick,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const imgRef = useRef<HTMLImageElement>(new Image());
  const [scale, setScale] = useState({ x: 1, y: 1, offsetX: 0, offsetY: 0 });

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const container = containerRef.current;
    const img = imgRef.current;
    if (!canvas || !container || !img.complete) return;

    // Масштабируем под контейнер, сохраняя пропорции
    const maxW = container.clientWidth;
    const maxH = window.innerHeight * 0.6;
    const ratio = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
    const drawW = img.naturalWidth * ratio;
    const drawH = img.naturalHeight * ratio;

    canvas.width = drawW;
    canvas.height = drawH;

    const scaleX = drawW / result.image.width;
    const scaleY = drawH / result.image.height;
    setScale({ x: scaleX, y: scaleY, offsetX: 0, offsetY: 0 });

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, drawW, drawH);
    ctx.drawImage(img, 0, 0, drawW, drawH);

    // Рисуем bbox
    result.detections.forEach((det: Detection, idx: number) => {
      const color = getClassColor(det.class_id);
      const isHighlighted = idx === highlightedIdx;

      const x1 = det.bbox.x_min * scaleX;
      const y1 = det.bbox.y_min * scaleY;
      const x2 = det.bbox.x_max * scaleX;
      const y2 = det.bbox.y_max * scaleY;

      // Рамка
      ctx.strokeStyle = color;
      ctx.lineWidth = isHighlighted ? 4 : 2;
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

      // Полупрозрачная заливка при подсветке
      if (isHighlighted) {
        ctx.fillStyle = color + "33";
        ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
      }

      // Подпись: «класс + %»
      const label = `${det.class_name} ${det.confidence_percent.toFixed(0)}%`;
      const fontSize = Math.max(11, 13 * ratio);
      ctx.font = `bold ${fontSize}px sans-serif`;
      const textW = ctx.measureText(label).width;
      const textH = fontSize + 4;

      // Фон подписи
      const labelY = y1 > textH + 2 ? y1 - textH : y1 + 2;
      ctx.fillStyle = color;
      ctx.fillRect(x1, labelY, textW + 8, textH);

      // Текст
      ctx.fillStyle = "#ffffff";
      ctx.fillText(label, x1 + 4, labelY + fontSize);
    });
  }, [result, highlightedIdx]);

  // Загружаем изображение
  useEffect(() => {
    const img = imgRef.current;
    img.onload = draw;
    img.src = imageUrl;
  }, [imageUrl, draw]);

  useEffect(() => {
    draw();
  }, [draw]);

  // Пересчитываем при resize
  useEffect(() => {
    const obs = new ResizeObserver(draw);
    if (containerRef.current) obs.observe(containerRef.current);
    return () => obs.disconnect();
  }, [draw]);

  // Клик по canvas: определяем, по какому bbox кликнули
  const handleCanvasClick = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const clickX = e.clientX - rect.left;
    const clickY = e.clientY - rect.top;

    for (let i = 0; i < result.detections.length; i++) {
      const det = result.detections[i];
      const x1 = det.bbox.x_min * scale.x;
      const y1 = det.bbox.y_min * scale.y;
      const x2 = det.bbox.x_max * scale.x;
      const y2 = det.bbox.y_max * scale.y;
      if (clickX >= x1 && clickX <= x2 && clickY >= y1 && clickY <= y2) {
        onDetectionClick(i);
        return;
      }
    }
    onDetectionClick(-1); // снимаем подсветку
  };

  // Скачивание PNG с рамками
  const downloadPng = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    canvas.toBlob((blob) => {
      if (blob) downloadBlob(blob, "detections.png");
    }, "image/png");
  };

  // Скачивание JSON
  const downloadJson = () => {
    const json = JSON.stringify(result, null, 2);
    const blob = new Blob([json], { type: "application/json" });
    downloadBlob(blob, "detections.json");
  };

  return (
    <div className="canvas-wrapper" ref={containerRef}>
      <canvas
        ref={canvasRef}
        onClick={handleCanvasClick}
        className="detection-canvas"
        title="Нажмите на рамку для подсветки"
      />
      <div className="download-buttons">
        <button onClick={downloadPng} className="btn-secondary">
          ⬇️ PNG с рамками
        </button>
        <button onClick={downloadJson} className="btn-secondary">
          ⬇️ JSON
        </button>
      </div>
    </div>
  );
};
