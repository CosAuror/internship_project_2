import React from "react";

interface ConfSliderProps {
  value: number;
  onChange: (val: number) => void;
  onPredict: () => void;
  loading: boolean;
  disabled: boolean;
}

/**
 * ConfSlider — слайдер порога уверенности и кнопка запуска инференса.
 */
export const ConfSlider: React.FC<ConfSliderProps> = ({
  value,
  onChange,
  onPredict,
  loading,
  disabled,
}) => {
  return (
    <div className="conf-slider-container">
      <div className="conf-row">
        <label htmlFor="conf-slider" className="conf-label">
          Порог уверенности
        </label>
        <span className="conf-value">{(value * 100).toFixed(0)}%</span>
      </div>
      <input
        id="conf-slider"
        type="range"
        min={0.01}
        max={1.0}
        step={0.01}
        value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        disabled={disabled}
        className="conf-input"
      />
      <div className="conf-labels">
        <span>1%</span>
        <span>50%</span>
        <span>100%</span>
      </div>
      <button
        className={`predict-btn ${loading ? "loading" : ""}`}
        onClick={onPredict}
        disabled={disabled || loading}
      >
        {loading ? (
          <>
            <span className="spinner" />
            Распознаю...
          </>
        ) : (
          "🔍 Распознать"
        )}
      </button>
    </div>
  );
};
