import { Injectable, NotFoundException } from '@nestjs/common';
import { Subject } from 'rxjs';
import {
  FrameInferenceEvent,
  TacticalAlert,
  TriageStatus,
} from '@/common/types';

export interface StreamEnvelope {
  kind: 'detection' | 'alert_update';
  payload: FrameInferenceEvent | TacticalAlert;
}

@Injectable()
export class EventsService {
  private readonly maxEvents = 300;
  private readonly maxAlerts = 120;
  private readonly events: FrameInferenceEvent[] = [];
  private readonly latestByCamera = new Map<string, FrameInferenceEvent>();
  private readonly alerts: TacticalAlert[] = [];
  private readonly lastAlertTimeByKey = new Map<string, number>();
  private totalFramesIngested = 0;
  private totalDetections = 0;

  readonly stream$ = new Subject<StreamEnvelope>();

  ingest(event: FrameInferenceEvent): {
    accepted: boolean;
    alertCreated: TacticalAlert | null;
  } {
    this.totalFramesIngested += 1;
    this.totalDetections += event.detections.length;

    this.events.unshift(event);
    if (this.events.length > this.maxEvents) {
      this.events.pop();
    }
    this.latestByCamera.set(event.camera_id, event);
    this.stream$.next({ kind: 'detection', payload: event });

    let createdAlert: TacticalAlert | null = null;
    if (event.alert_triggered && event.alert_reason) {
      const dedupeKey = `${event.camera_id}:${event.severity}:${event.alert_reason}`;
      const nowMs = Date.now();
      const prevMs = this.lastAlertTimeByKey.get(dedupeKey) ?? 0;

      // Cooldown prevents flooding operators with identical consecutive-frame alerts
      if (nowMs - prevMs >= 4000) {
        this.lastAlertTimeByKey.set(dedupeKey, nowMs);
        createdAlert = {
          alert_id: `alrt_${nowMs.toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
          event_id: event.event_id,
          camera_id: event.camera_id,
          camera_name: event.camera_name,
          sector: event.sector,
          severity: event.severity,
          reason: event.alert_reason,
          timestamp_utc: event.timestamp_utc,
          status: 'OPEN',
          detections: event.detections,
        };
        this.alerts.unshift(createdAlert);
        if (this.alerts.length > this.maxAlerts) {
          this.alerts.pop();
        }
        this.stream$.next({ kind: 'alert_update', payload: createdAlert });
      }
    }

    return { accepted: true, alertCreated: createdAlert };
  }

  getLatestByCamera(): FrameInferenceEvent[] {
    return Array.from(this.latestByCamera.values());
  }

  getRecentEvents(limit = 40): FrameInferenceEvent[] {
    return this.events.slice(0, Math.max(1, Math.min(200, limit)));
  }

  getAlerts(status?: TriageStatus): TacticalAlert[] {
    if (!status) {
      return [...this.alerts];
    }
    return this.alerts.filter((a) => a.status === status);
  }

  triageAlert(
    alertId: string,
    action: Exclude<TriageStatus, 'OPEN'>,
    operatorNote?: string,
  ): TacticalAlert {
    const found = this.alerts.find((a) => a.alert_id === alertId);
    if (!found) {
      throw new NotFoundException(`Alert ${alertId} not found`);
    }
    found.status = action;
    found.operator_note = operatorNote;
    found.updated_at_utc = new Date().toISOString();
    this.stream$.next({ kind: 'alert_update', payload: { ...found } });
    return found;
  }

  getStats() {
    const latest = this.getLatestByCamera();
    const avgLatencyMs =
      latest.length > 0
        ? Number(
            (
              latest.reduce((acc, item) => acc + item.inference_ms, 0) /
              latest.length
            ).toFixed(2),
          )
        : 0;
    const avgFps =
      latest.length > 0
        ? Number(
            (
              latest.reduce((acc, item) => acc + item.fps_estimate, 0) /
              latest.length
            ).toFixed(1),
          )
        : 0;

    return {
      total_frames_ingested: this.totalFramesIngested,
      total_detections: this.totalDetections,
      active_cameras: latest.length,
      open_alerts: this.alerts.filter((a) => a.status === 'OPEN').length,
      escalated_alerts: this.alerts.filter((a) => a.status === 'ESCALATED').length,
      avg_inference_ms: avgLatencyMs,
      avg_fps: avgFps,
    };
  }
}
