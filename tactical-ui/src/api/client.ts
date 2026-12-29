import type {
  BenchmarkReport,
  CameraSummary,
  ControlPlaneStats,
  FrameInferenceEvent,
  ModelArtifactsSummary,
  TacticalAlert,
  TriageStatus,
} from '../types';

const VISION_BASE = import.meta.env.VITE_VISION_API_URL ?? '/vision-api';
const CONTROL_BASE = import.meta.env.VITE_CONTROL_API_URL ?? '/control-api';

export async function fetchCameras(): Promise<CameraSummary[]> {
  const res = await fetch(`${VISION_BASE}/api/v1/cameras`);
  if (!res.ok) throw new Error('Failed to load cameras');
  return res.json();
}

export async function fetchLatestTracks(): Promise<FrameInferenceEvent[]> {
  const res = await fetch(`${CONTROL_BASE}/api/v1/events/latest`);
  if (!res.ok) return [];
  return res.json();
}

export async function fetchAlerts(): Promise<TacticalAlert[]> {
  const res = await fetch(`${CONTROL_BASE}/api/v1/events/alerts`);
  if (!res.ok) return [];
  return res.json();
}

export async function fetchStats(): Promise<ControlPlaneStats | null> {
  const res = await fetch(`${CONTROL_BASE}/api/v1/events/stats`);
  if (!res.ok) return null;
  return res.json();
}

export async function triageAlert(
  alertId: string,
  action: Exclude<TriageStatus, 'OPEN'>,
  operatorNote?: string,
): Promise<TacticalAlert> {
  const res = await fetch(`${CONTROL_BASE}/api/v1/events/alerts/${alertId}/triage`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ action, operator_note: operatorNote }),
  });
  if (!res.ok) throw new Error('Failed to triage alert');
  return res.json();
}

export async function runLiveBenchmark(frames = 20): Promise<BenchmarkReport> {
  const res = await fetch(`${VISION_BASE}/api/v1/benchmark?frames=${frames}`);
  if (!res.ok) throw new Error('Benchmark failed');
  return res.json();
}

export async function inferUploadedFrame(
  cameraId: string,
  file: File,
): Promise<FrameInferenceEvent> {
  const fd = new FormData();
  fd.append('file', file);
  const res = await fetch(
    `${VISION_BASE}/api/v1/infer?camera_id=${encodeURIComponent(cameraId)}`,
    { method: 'POST', body: fd },
  );
  if (!res.ok) throw new Error('Image inference failed');
  return res.json();
}

export async function fetchModelSummary(): Promise<ModelArtifactsSummary | null> {
  const res = await fetch(`${VISION_BASE}/api/v1/models/summary`);
  if (!res.ok) return null;
  return res.json();
}

export function getSnapshotUrl(cameraId: string, cacheBust: number): string {
  return `${VISION_BASE}/api/v1/streams/${encodeURIComponent(cameraId)}/snapshot.jpg?t=${cacheBust}`;
}

export function getSseStreamUrl(): string {
  return `${CONTROL_BASE}/api/v1/events/stream`;
}
