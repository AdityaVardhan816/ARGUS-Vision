import { useEffect, useRef, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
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
import { TacticalHeader, type WorkspaceTab } from './components/TacticalHeader';
import { TelemetryStrip } from './components/TelemetryStrip';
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
  const [latencyHistory, setLatencyHistory] = useState<number[]>([78, 84, 92, 81, 76, 89, 83]);
  const [selectedCameraId, setSelectedCameraId] = useState('CAM-DEL-01');
  const [sseConnected, setSseConnected] = useState(false);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>('ops');
  const [tick, setTick] = useState(0);
  const [bootPhase, setBootPhase] = useState(true);
  const pendingDetectionsRef = useRef<Record<string, FrameInferenceEvent>>({});

  useEffect(() => {
    const timer = setTimeout(() => setBootPhase(false), 750);
    return () => clearTimeout(timer);
  }, []);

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

  // Periodic snapshot refresh & rolling sparkline sync
  useEffect(() => {
    const id = setInterval(() => {
      setTick((t) => t + 1);
      void fetchStats().then((s) => {
        if (!s) return;
        setStats(s);
        if (s.avg_inference_ms > 0) {
          setLatencyHistory((prev) => [...prev.slice(-27), s.avg_inference_ms]);
        }
      });
    }, 900);
    return () => clearInterval(id);
  }, []);

  // Live NestJS SSE subscription
  useEffect(() => {
    const es = new EventSource(getSseStreamUrl());
    es.onopen = () => setSseConnected(true);
    es.onerror = () => setSseConnected(false);

    es.addEventListener('detection', (ev: MessageEvent<string>) => {
      const parsed = JSON.parse(ev.data) as FrameInferenceEvent;
      pendingDetectionsRef.current[parsed.camera_id] = parsed;
    });

    const flushId = setInterval(() => {
      const buffered = pendingDetectionsRef.current;
      if (Object.keys(buffered).length > 0) {
        pendingDetectionsRef.current = {};
        setLatestByCamera((prev) => ({ ...prev, ...buffered }));
      }
    }, 350);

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

    return () => {
      clearInterval(flushId);
      es.close();
    };
  }, []);

  function handleAlertUpdated(updated: TacticalAlert) {
    setAlerts((prev) => prev.map((a) => (a.alert_id === updated.alert_id ? updated : a)));
  }

  function handleReplayBoot() {
    setBootPhase(true);
    setTimeout(() => setBootPhase(false), 750);
  }

  return (
    <div className="min-h-screen lg:h-screen lg:overflow-hidden bg-[#04070f] text-[#e8ecf4] flex flex-col relative">
      {/* Subtle Ambient Defense Command Radial Glow */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,rgba(14,165,233,0.09),transparent_58%)]"
      />

      {/* Non-blocking Fast Tactical HUD Sweep */}
      <AnimatePresence>
        {bootPhase && (
          <motion.div
            initial={{ opacity: 0.95 }}
            animate={{ opacity: 0.95 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.35 }}
            onClick={() => setBootPhase(false)}
            className="fixed inset-0 z-50 bg-[#04070f]/92 backdrop-blur-md flex flex-col items-center justify-center gap-3 font-mono cursor-pointer"
          >
            <motion.div
              initial={{ scale: 0.85, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              className="text-xs tracking-[0.35em] text-cyan-300 font-semibold"
            >
              ARGUS // VISION C2 INITIALIZING
            </motion.div>
            <div className="w-64 h-1 bg-slate-800 rounded-full overflow-hidden">
              <motion.div
                initial={{ width: '0%' }}
                animate={{ width: '100%' }}
                transition={{ duration: 0.65, ease: 'easeOut' }}
                className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400"
              />
            </div>
            <div className="text-[10px] text-slate-500">
              ONNX RUNTIME · KALMAN-IOU · WGS84 GEO-PROJECTION
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <TacticalHeader
        stats={stats}
        sseConnected={sseConnected}
        activeTab={activeTab}
        onTabChange={setActiveTab}
        onReplayBoot={handleReplayBoot}
      />

      <main className="relative z-10 flex-1 min-h-0 max-w-[1680px] w-full mx-auto p-3 flex flex-col">
        <AnimatePresence mode="wait">
          {activeTab === 'ops' && (
            <motion.div
              key="ops"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="grid grid-cols-1 lg:grid-cols-12 gap-3 flex-1 min-h-0"
            >
              {/* Main Stage: Optical Feeds + Dual Geospatial Radars */}
              <div className="lg:col-span-8 flex flex-col gap-3 min-h-0">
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

              {/* Right Command Rail: Live Sparkline Telemetry + Hover-Locked Triage */}
              <div className="lg:col-span-4 flex flex-col gap-3 min-h-0">
                <TelemetryStrip
                  latencyHistory={latencyHistory}
                  latestByCamera={latestByCamera}
                  stats={stats}
                />
                <AlertTriageFeed alerts={alerts} onAlertUpdated={handleAlertUpdated} />
              </div>
            </motion.div>
          )}

          {activeTab === 'geo' && (
            <motion.div
              key="geo"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="flex-1 min-h-0 overflow-y-auto hud-scroll"
            >
              <GeoSituationMap
                cameras={cameras}
                latestByCamera={latestByCamera}
                selectedCameraId={selectedCameraId}
                onSelectCamera={setSelectedCameraId}
                expanded
              />
            </motion.div>
          )}

          {activeTab === 'lab' && (
            <motion.div
              key="lab"
              initial={{ opacity: 0, y: 6 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18 }}
              className="flex-1 min-h-0 overflow-y-auto hud-scroll"
            >
              <InferenceLabPanel cameras={cameras} />
            </motion.div>
          )}
        </AnimatePresence>
      </main>
    </div>
  );
}
