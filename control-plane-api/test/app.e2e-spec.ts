import { INestApplication, ValidationPipe, VersioningType } from '@nestjs/common';
import { Test } from '@nestjs/testing';
import request from 'supertest';
import { AppModule } from '@/app.module';

describe('ARGUS Control Plane API (e2e)', () => {
  let app: INestApplication;

  beforeAll(async () => {
    const moduleRef = await Test.createTestingModule({
      imports: [AppModule],
    }).compile();

    app = moduleRef.createNestApplication();
    app.enableVersioning({ type: VersioningType.URI, defaultVersion: '1' });
    app.setGlobalPrefix('api', { exclude: ['/health'] });
    app.useGlobalPipes(new ValidationPipe({ whitelist: true, transform: true }));
    await app.init();
  });

  afterAll(async () => {
    await app.close();
  });

  it('POST /api/v1/events/ingest -> GET alerts -> POST triage -> GET stats', async () => {
    const sample = {
      event_id: 'evt_e2e_1',
      camera_id: 'CAM-DEL-01',
      camera_name: 'NCR Perimeter North',
      sector: 'DELHI-NORTH',
      frame_index: 5,
      timestamp_utc: new Date().toISOString(),
      inference_ms: 12.4,
      detect_ms: 6.2,
      classify_ms: 4.1,
      track_ms: 2.1,
      fps_estimate: 80.6,
      blur_score: 95.0,
      detections: [
        {
          track_id: 7,
          label: 'uav_drone',
          attribute_label: 'quadcopter_uav',
          confidence: 0.94,
          attribute_confidence: 0.9,
          bbox: { x1: 280, y1: 150, x2: 320, y2: 182 },
          velocity_px_s: [8.0, 1.5],
          geo: { lat: 28.7048, lng: 77.1025, in_restricted_zone: true },
          severity: 'CRITICAL',
        },
      ],
      alert_triggered: true,
      alert_reason: 'Restricted zone aerial intrusion: quadcopter_uav (#T7)',
      severity: 'CRITICAL',
    };

    const ingestRes = await request(app.getHttpServer())
      .post('/api/v1/events/ingest')
      .send(sample)
      .expect(201);

    const alertId = ingestRes.body.alertCreated.alert_id;
    expect(alertId).toBeDefined();

    await request(app.getHttpServer())
      .post(`/api/v1/events/alerts/${alertId}/triage`)
      .send({ action: 'ACKNOWLEDGED', operator_note: 'Verified visual lock' })
      .expect(201);

    const healthRes = await request(app.getHttpServer()).get('/health').expect(200);
    expect(healthRes.body.status).toBe('ok');
    expect(healthRes.body.stats.total_frames_ingested).toBe(1);
    expect(healthRes.body.stats.open_alerts).toBe(0);
  });
});
