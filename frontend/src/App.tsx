import React, { useCallback, useState } from "react";
import type { AppState, PredictResponse } from "./types/api";
import { predict } from "./api/predict";
import { UploadZone } from "./components/UploadZone";
import { ConfSlider } from "./components/ConfSlider";
import { ImageCanvas } from "./components/ImageCanvas";
import { SidePanel } from "./components/SidePanel";
import "./App.css";

/**
 * App — корневой компонент приложения Retail CV.
 *
 * Управляет состояниями: idle → loading → result/error/empty
 */
const App: React.FC = () => {
  const [file, setFile] = useState<File | null>(null);
  const [imageUrl, setImageUrl] = useState<string | null>(null);
  const [conf, setConf] = useState(0.25);
  const [state, setState] = useState<AppState>("idle");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [highlightedIdx, setHighlightedIdx] = useState<number | null>(null);

  // Обработка выбора файла
  const handleFile = useCallback((f: File) => {
    setFile(f);
    setResult(null);
    setError(null);
    setState("idle");
    setHighlightedIdx(null);

    // Превью
    const url = URL.createObjectURL(f);
    setImageUrl(url);
  }, []);

  // Запуск инференса
  const handlePredict = useCallback(async () => {
    if (!file) return;
    setState("loading");
    setError(null);
    setHighlightedIdx(null);

    try {
      const res = await predict({ file, conf });
      setResult(res);
      setState(res.count === 0 ? "empty" : "result");
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Неизвестная ошибка");
      setState("error");
    }
  }, [file, conf]);

  const handleDetectionClick = (idx: number) => {
    setHighlightedIdx(idx < 0 ? null : idx);
  };

  const isLoading = state === "loading";
  const hasFile = file !== null;
  const hasResult = state === "result" && result !== null;

  return (
    <div className="app">
      {/* Заголовок */}
      <header className="app-header">
        <div className="header-inner">
          <span className="header-logo">🛒</span>
          <div>
            <h1 className="header-title">Retail CV</h1>
            <p className="header-subtitle">Инвентаризация по фотографии</p>
          </div>
        </div>
      </header>

      <main className="app-main">
        {/* Левая колонка: загрузка + управление */}
        <div className="left-col">
          {/* Зона загрузки */}
          {!hasFile ? (
            <UploadZone onFile={handleFile} disabled={isLoading} />
          ) : (
            <div className="file-info">
              <span className="file-icon">📸</span>
              <span className="file-name">{file.name}</span>
              <button
                className="btn-ghost"
                onClick={() => {
                  setFile(null);
                  setImageUrl(null);
                  setResult(null);
                  setState("idle");
                }}
              >
                Убрать
              </button>
            </div>
          )}

          {/* Слайдер и кнопка */}
          <ConfSlider
            value={conf}
            onChange={setConf}
            onPredict={handlePredict}
            loading={isLoading}
            disabled={!hasFile}
          />

          {/* Превью + canvas */}
          {imageUrl && (
            <div className="preview-area">
              {hasResult && result ? (
                <ImageCanvas
                  imageUrl={imageUrl}
                  result={result}
                  highlightedIdx={highlightedIdx}
                  onDetectionClick={handleDetectionClick}
                />
              ) : (
                <img
                  src={imageUrl}
                  alt="Превью"
                  className="preview-img"
                />
              )}
            </div>
          )}

          {/* Состояния */}
          {isLoading && (
            <div className="status-msg loading-msg">
              <span className="spinner" /> Распознаю объекты...
            </div>
          )}
          {state === "error" && error && (
            <div className="status-msg error-msg">
              ❌ <strong>Ошибка:</strong> {error}
            </div>
          )}
          {state === "empty" && (
            <div className="status-msg empty-msg">
              😕 Объекты не найдены. Попробуйте снизить порог уверенности.
            </div>
          )}
        </div>

        {/* Правая колонка: результаты */}
        {hasResult && result && (
          <div className="right-col">
            <SidePanel
              result={result}
              highlightedIdx={highlightedIdx}
              onRowClick={handleDetectionClick}
            />
          </div>
        )}
      </main>
    </div>
  );
};

export default App;
