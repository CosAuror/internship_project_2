/**
 * api.ts — TypeScript-типы для API retail-cv
 */

export interface BBox {
  x_min: number;
  y_min: number;
  x_max: number;
  y_max: number;
}

export interface Detection {
  class_id: number;
  class_name: string;
  confidence: number;
  confidence_percent: number;
  bbox: BBox;
  bbox_normalized: BBox;
}

export interface ImageInfo {
  width: number;
  height: number;
}

export interface PredictResponse {
  image: ImageInfo;
  inference_time_ms: number;
  count: number;
  detections: Detection[];
}

export type AppState = "idle" | "loading" | "result" | "error" | "empty";
