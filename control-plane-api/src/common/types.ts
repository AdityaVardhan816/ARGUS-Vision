export type SeverityLevel = 'INFO' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type TriageStatus = 'OPEN' | 'ACKNOWLEDGED' | 'ESCALATED' | 'DISMISSED';

export interface GeoPoint {
  lat: number;
  lng: number;
  in_restricted_zone: boolean;
}

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface TrackedDetection {
  track_id: number;
  label: string;
  attribute_label: string;
  confidence: number;
  attribute_confidence: number;
  bbox: BoundingBox;
  velocity_px_s: [number, number];
  geo: GeoPoint;
  severity: SeverityLevel;
}

export interface FrameInferenceEvent {
  event_id: string;
  camera_id: string;
  camera_name: string;
  sector: string;
  frame_index: number;
  timestamp_utc: string;
  inference_ms: number;
  detect_ms: number;
  classify_ms: number;
  track_ms: number;
  fps_estimate: number;
  blur_score: number;
  detections: TrackedDetection[];
  alert_triggered: boolean;
  alert_reason?: string | null;
  severity: SeverityLevel;
}

export interface TacticalAlert {
  alert_id: string;
  event_id: string;
  camera_id: string;
  camera_name: string;
  sector: string;
  severity: SeverityLevel;
  reason: string;
  timestamp_utc: string;
  status: TriageStatus;
  operator_note?: string;
  updated_at_utc?: string;
  detections: TrackedDetection[];
}
