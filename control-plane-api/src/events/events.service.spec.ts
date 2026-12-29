import { NotFoundException } from '@nestjs/common';
import { EventsService } from '@/events/events.service';
import { FrameInferenceEvent } from '@/common/types';

function makeEvent(overrides: Partial<FrameInferenceEvent> = {}): FrameInferenceEvent {
  return {
    event_id: 'evt_test_1',
    camera_id: 'CAM-BLR-04',
    camera_name: 'UAV Test Range Pad',
    sector: 'AIRSPACE-SOUTH',
    frame_index: 1,
    timestamp_utc: new Date().toISOString(),
    inference_ms: 14.2,
    detect_ms: 7.1,
    classify_ms: 4.5,
    track_ms: 2.6,
    fps_estimate: 70.4,
    blur_score: 120.5,
    detections: [
      {
        track_id: 1,
        label: 'uav_drone',
        attribute_label: 'quadcopter_uav',
        confidence: 0.91,
        attribute_confidence: 0.88,
        bbox: { x1: 300, y1: 140, x2: 340, y2: 175 },
        velocity_px_s: [12.5, -2.0],
        geo: { lat: 13.1989, lng: 77.7066, in_restricted_zone: true },
        severity: 'CRITICAL',
      },
    ],
    alert_triggered: true,
    alert_reason: 'Restricted zone aerial intrusion: quadcopter_uav (#T1)',
    severity: 'CRITICAL',
    ...overrides,
  };
}

describe('EventsService', () => {
  it('ingests events, deduplicates immediate alert storms, and handles operator triage', () => {
    const svc = new EventsService();

    const first = svc.ingest(makeEvent());
    expect(first.accepted).toBe(true);
    expect(first.alertCreated).not.toBeNull();
    expect(first.alertCreated?.status).toBe('OPEN');

    // Immediate identical alert within 4s cooldown should not create duplicate
    const second = svc.ingest(makeEvent({ event_id: 'evt_test_2', frame_index: 2 }));
    expect(second.alertCreated).toBeNull();
    expect(svc.getAlerts('OPEN')).toHaveLength(1);

    const alertId = first.alertCreated!.alert_id;
    const triaged = svc.triageAlert(alertId, 'ESCALATED', 'Dispatch C-UAS team');
    expect(triaged.status).toBe('ESCALATED');
    expect(triaged.operator_note).toBe('Dispatch C-UAS team');
    expect(svc.getStats().escalated_alerts).toBe(1);
  });

  it('throws NotFoundException when triaging unknown alert id', () => {
    const svc = new EventsService();
    expect(() => svc.triageAlert('missing_id', 'ACKNOWLEDGED')).toThrow(NotFoundException);
  });
});
