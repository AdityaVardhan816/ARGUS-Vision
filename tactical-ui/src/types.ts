export type SeverityLevel = 'INFO' | 'MEDIUM' | 'HIGH' | 'CRITICAL';
export type TriageStatus = 'OPEN' | 'ACKNOWLEDGED' | 'ESCALATED' | 'DISMISSED';

export interface CameraSummary {
  camera_id: string;
  name: string;
  sector: string;
  lat: number;
  lng: number;
  heading_deg: number;
  source: string;
  last_fps: number;
  last_inference_ms: number;
  active_tracks: number;
  severity: SeverityLevel;
}

export interface TrackedDetection {
  track_id: number;
  label: string;
  attribute_label: string;
  confidence: number;
  attribute_confidence: number;
  bbox: { x1: number; y1: number; x2: number; y2: number };
  velocity_px_s: [number, number];
  geo: { lat: number; lng: number; in_restricted_zone: boolean };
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
  detections: TrackedDetection[];
}

export interface ControlPlaneStats {
  total_frames_ingested: number;
  total_detections: number;
  active_cameras: number;
  open_alerts: number;
  escalated_alerts: number;
  avg_inference_ms: number;
  avg_fps: number;
}

export interface BenchmarkReport {
  frames_evaluated: number;
  p50_ms: number;
  p95_ms: number;
  p99_ms: number;
  mean_ms: number;
  throughput_fps: number;
}
