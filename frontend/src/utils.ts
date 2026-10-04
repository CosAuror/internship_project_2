/**
 * utils.ts — вспомогательные функции для UI
 */

/**
 * Цвета для разных классов детекции (циклически по class_id)
 */
const PALETTE = [
  "#ef4444", "#f97316", "#eab308", "#22c55e", "#06b6d4",
  "#6366f1", "#a855f7", "#ec4899", "#14b8a6", "#f59e0b",
  "#84cc16", "#0ea5e9", "#8b5cf6", "#d946ef", "#10b981",
  "#f43f5e", "#3b82f6", "#a3e635", "#fb923c", "#34d399",
];

/**
 * Возвращает цвет для данного class_id
 */
export function getClassColor(classId: number): string {
  return PALETTE[classId % PALETTE.length];
}

/**
 * Форматирует имя класса: подчёркивания → пробелы, capitalize
 */
export function formatClassName(name: string): string {
  return name
    .replace(/_/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

/**
 * Проверяет, является ли файл допустимым изображением
 */
export function isValidImageFile(file: File): boolean {
  return ["image/jpeg", "image/png", "image/webp"].includes(file.type);
}

/**
 * Проверяет размер файла (до maxMb МБ)
 */
export function isFileSizeOk(file: File, maxMb = 10): boolean {
  return file.size <= maxMb * 1024 * 1024;
}

/**
 * Сохраняет blob как файл через ссылку
 */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  URL.revokeObjectURL(url);
}
