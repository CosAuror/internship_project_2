import React from "react";
import type { Detection, PredictResponse } from "../types/api";
import { formatClassName, getClassColor } from "../utils";

interface SidePanelProps {
  result: PredictResponse;
  highlightedIdx: number | null;
  onRowClick: (idx: number) => void;
}

/**
 * SidePanel — боковая панель со статистикой, классами и таблицей детекций.
 * Клик по строке подсвечивает соответствующую рамку на canvas.
 */
export const SidePanel: React.FC<SidePanelProps> = ({
  result,
  highlightedIdx,
  onRowClick,
}) => {
  // Сводка по классам
  const classSummary = result.detections.reduce<Record<string, number>>(
    (acc, det) => {
      acc[det.class_name] = (acc[det.class_name] ?? 0) + 1;
      return acc;
    },
    {}
  );

  return (
    <div className="side-panel">
      {/* Общая статистика */}
      <div className="stat-card">
        <div className="stat-label">Найдено объектов</div>
        <div className="stat-value">{result.count}</div>
        <div className="stat-sub">
          {result.image.width} × {result.image.height} пикс ·{" "}
          {result.inference_time_ms.toFixed(0)} мс
        </div>
      </div>

      {/* Сводка по классам */}
      {Object.keys(classSummary).length > 0 && (
        <div className="class-summary">
          <h3 className="panel-title">Классы</h3>
          <ul className="class-list">
            {Object.entries(classSummary)
              .sort((a, b) => b[1] - a[1])
              .map(([name, count]) => {
                const classId = result.detections.find(
                  (d) => d.class_name === name
                )?.class_id ?? 0;
                return (
                  <li key={name} className="class-item">
                    <span
                      className="class-dot"
                      style={{ background: getClassColor(classId) }}
                    />
                    <span className="class-name">{formatClassName(name)}</span>
                    <span className="class-count">{count}</span>
                  </li>
                );
              })}
          </ul>
        </div>
      )}

      {/* Таблица детекций */}
      <div className="detections-table-wrapper">
        <h3 className="panel-title">Детекции</h3>
        <div className="table-scroll">
          <table className="detections-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Класс</th>
                <th>%</th>
                <th>X1,Y1</th>
                <th>X2,Y2</th>
              </tr>
            </thead>
            <tbody>
              {result.detections.map((det: Detection, idx: number) => (
                <tr
                  key={idx}
                  className={`det-row ${highlightedIdx === idx ? "highlighted" : ""}`}
                  onClick={() => onRowClick(idx === highlightedIdx ? -1 : idx)}
                  style={{
                    borderLeft: `3px solid ${getClassColor(det.class_id)}`,
                  }}
                >
                  <td>{idx + 1}</td>
                  <td title={det.class_name}>
                    {formatClassName(det.class_name)}
                  </td>
                  <td>
                    <span
                      className="conf-badge"
                      style={{ background: getClassColor(det.class_id) }}
                    >
                      {det.confidence_percent.toFixed(0)}
                    </span>
                  </td>
                  <td>
                    {det.bbox.x_min.toFixed(0)},{det.bbox.y_min.toFixed(0)}
                  </td>
                  <td>
                    {det.bbox.x_max.toFixed(0)},{det.bbox.y_max.toFixed(0)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
