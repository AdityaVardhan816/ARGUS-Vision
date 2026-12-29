import { useEffect, useState } from 'react';
import {
  fetchAlerts,
  fetchCameras,
  fetchLatestTracks,
  fetchStats,
  getSseStreamUrl,
} from './api/client';
import { AlertTriageFeed } from './components/AlertTriageFeed';
import { CameraWall } from './components/CameraWall';
import { GeoSituationMap } from './components/GeoSituationMap';
import { InferenceLabPanel } from './components/InferenceLabPanel';
import { TacticalHeader } from './components/TacticalHeader';
import type {
  CameraSummary,
  ControlPlaneStats,
  FrameInferenceEvent,
  TacticalAlert,
} from './types';

export function App() {
  const [cameras, setCameras] = useState<CameraSummary[]>([]);
  const [latestByCamera, setLatestByCamera] = useState<Record<string, FrameInferenceEvent>>({});
  const [alerts, setAlerts] = useState<TacticalAlert[]>([]);
  const [stats, setStats] = useState<ControlPlaneStats | null>(null);
  const [selectedCameraId, setSelectedCameraId] = useState('CAM-DEL-01');
  const [sseConnected, setSseConnected] = useState(false);
  const [activeTab, setActiveTab] = useState<'ops' | 'lab'>('ops');
  const [tick, setTick] = useState(0);

  useEffect(() => {
    void (async () => {
      try {
        const [cams, latest, alertRows, statObj] = await Promise.all([
          fetchCameras(),
          fetchLatestTracks(),
          fetchAlerts(),
          fetchStats(),
        ]);
        setCameras(cams);
        if (cams.length > 0) setSelectedCameraId(cams[0].camera_id);
        const map: Record<string, FrameInferenceEvent> = {};
        latest.forEach((evt) => {
          map[evt.camera_id] = evt;
        });
        setLatestByCamera(map);
        setAlerts(alertRows);
        setStats(statObj);
      } catch {
        // Initial retry happens via polling loop below
      }
    })();
  }, []);

  // Periodic snapshot refresh & fallback stats sync
  useEffect(() => {
    const id = setInterval(() => {
      setTick((t) => t + 1);
      void fetchStats().then((s) => s && setStats(s));
    }, 1000);
    return () => clearInterval(id);
  }, []);

  // Live NestJS SSE subscription
  useEffect(() => {
    const es = new EventSource(getSseStreamUrl());
    es.onopen = () => setSseConnected(true);
    es.onerror = () => setSseConnected(false);

    es.addEventListener('detection', (ev: MessageEvent<string>) => {
      const parsed = JSON.parse(ev.data) as FrameInferenceEvent;
      setLatestByCamera((prev) => ({ ...prev, [parsed.camera_id]: parsed }));
    });

    es.addEventListener('alert_update', (ev: MessageEvent<string>) => {
      const parsed = JSON.parse(ev.data) as TacticalAlert;
      setAlerts((prev) => {
        const exists = prev.some((a) => a.alert_id === parsed.alert_id);
        if (exists) {
          return prev.map((a) => (a.alert_id === parsed.alert_id ? parsed : a));
        }
        return [parsed, ...prev].slice(0, 80);
      });
    });

    return () => es.close();
  }, []);

  function handleAlertUpdated(updated: TacticalAlert) {
    setAlerts((prev) => prev.map((a) => (a.alert_id === updated.alert_id ? updated : a)));
  }

  return (
    <div className="min-h-screen bg-[#050912] text-[#F2EFE6]">
      <TacticalHeader
        stats={stats}
        sseConnected={sseConnected}
        activeTab={activeTab}
        onTabChange={setActiveTab}
      />

      <main className="max-w-[1600px] mx-auto p-4">
        {activeTab === 'ops' ? (
          <div className="grid grid-cols-1 lg:grid-cols-12 gap-4">
            <div className="lg:col-span-8 space-y-4">
              <CameraWall
                cameras={cameras}
                latestByCamera={latestByCamera}
                selectedCameraId={selectedCameraId}
                onSelectCamera={setSelectedCameraId}
                tick={tick}
              />
              <GeoSituationMap
                cameras={cameras}
                latestByCamera={latestByCamera}
                selectedCameraId={selectedCameraId}
                onSelectCamera={setSelectedCameraId}
              />
            </div>

            <div className="lg:col-span-4">
              <AlertTriageFeed alerts={alerts} onAlertUpdated={handleAlertUpdated} />
            </div>
          </div>
        ) : (
          <InferenceLabPanel cameras={cameras} />
        )}
      </main>
    </div>
  );
}
export default App;
