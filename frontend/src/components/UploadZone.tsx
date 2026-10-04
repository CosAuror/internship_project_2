import React, { useCallback, useRef, useState } from "react";
import { isFileSizeOk, isValidImageFile } from "../utils";

interface UploadZoneProps {
  onFile: (file: File) => void;
  disabled?: boolean;
}

/**
 * UploadZone — зона загрузки файла с drag-and-drop и кнопкой выбора.
 * Клиентская валидация формата и размера.
 */
export const UploadZone: React.FC<UploadZoneProps> = ({ onFile, disabled }) => {
  const [dragging, setDragging] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const handleFile = useCallback(
    (file: File) => {
      setError(null);
      if (!isValidImageFile(file)) {
        setError("Неверный формат. Поддерживаются: JPG, PNG, WEBP");
        return;
      }
      if (!isFileSizeOk(file)) {
        setError("Файл слишком большой (максимум 10 МБ)");
        return;
      }
      onFile(file);
    },
    [onFile]
  );

  const onDrop = useCallback(
    (e: React.DragEvent) => {
      e.preventDefault();
      setDragging(false);
      if (disabled) return;
      const file = e.dataTransfer.files[0];
      if (file) handleFile(file);
    },
    [disabled, handleFile]
  );

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setDragging(true);
  };
  const onDragLeave = () => setDragging(false);

  const onInputChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) handleFile(file);
    e.target.value = "";
  };

  return (
    <div
      className={`upload-zone ${dragging ? "dragging" : ""} ${disabled ? "disabled" : ""}`}
      onDrop={onDrop}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onClick={() => !disabled && inputRef.current?.click()}
      role="button"
      tabIndex={0}
      onKeyDown={(e) => e.key === "Enter" && !disabled && inputRef.current?.click()}
      aria-label="Перетащите изображение или нажмите для выбора"
    >
      <input
        ref={inputRef}
        type="file"
        accept="image/jpeg,image/png,image/webp"
        onChange={onInputChange}
        style={{ display: "none" }}
      />
      <div className="upload-icon">🖼️</div>
      <p className="upload-text">
        Перетащите изображение сюда
        <br />
        <span className="upload-subtext">или нажмите для выбора</span>
      </p>
      <p className="upload-formats">JPG, PNG, WEBP · до 10 МБ</p>
      {error && <p className="upload-error">{error}</p>}
    </div>
  );
};
