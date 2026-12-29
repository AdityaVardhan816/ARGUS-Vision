import { useEffect, useState } from 'react';
import { Grid2X2, Maximize2, Minimize2, Radio, ShieldAlert } from 'lucide-react';
import { getSnapshotUrl } from '../api/client';
import type { CameraSummary, FrameInferenceEvent } from '../types';

interface CameraWallProps {
  cameras: CameraSummary[];
  latestByCamera: Record<string, FrameInferenceEvent>;
  selectedCameraId: string;
  onSelectCamera: (id: string) => void;
  tick: number;
}

const SEV_BADGE: Record<string, string> = {
  CRITICAL: 'bg-rose-500/25 text-rose-200 border-rose-400/60',
  HIGH: 'bg-amber-500/25 text-amber-200 border-amber-400/55',
  MEDIUM: 'bg-sky-500/20 text-sky-200 border-sky-400/50',
  INFO: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/40',
};

/** Pre-decodes next JPEG frame offscreen before swapping URLs to prevent flicker. */
function SmoothFeedImage({
  cameraId,
  tick,
  alt,
  className,
}: {
  cameraId: string;
  tick: number;
  alt: string;
  className?: string;
}) {
  const [visibleSrc, setVisibleSrc] = useState(() => getSnapshotUrl(cameraId, tick));

  useEffect(() => {
    let active = true;
    const nextUrl = getSnapshotUrl(cameraId, tick);
    const loader = new Image();
    loader.src = nextUrl;
    const commit = () => {
      if (active) setVisibleSrc(nextUrl);
    };
    if (typeof loader.decode === 'function') {
      loader.decode().then(commit).catch(() => {
        loader.onload = commit;
      });
    } else {
      loader.onload = commit;
    }
    return () => {
      active = false;
    };
  }, [cameraId, tick]);

  return <img src={visibleSrc} alt={alt} className={className} />;
}

/** Minimal SVG HUD corner targeting brackets */
function CornerReticles({ threat }: { threat: boolean }) {
  const color = threat ? 'border-rose-400/80' : 'border-cyan-400/60';
  return (
    <div className="pointer-events-none absolute inset-2 z-20">
      <span className={`absolute top-0 left-0 w-2.5 h-2.5 border-t-2 border-l-2 ${color}`} />
      <span className={`absolute top-0 right-0 w-2.5 h-2.5 border-t-2 border-r-2 ${color}`} />
      <span className={`absolute bottom-0 left-0 w-2.5 h-2.5 border-b-2 border-l-2 ${color}`} />
      <span className={`absolute bottom-0 right-0 w-2.5 h-2.5 border-b-2 border-r-2 ${color}`} />
    </div>
  );
}

export function CameraWall({
  cameras,
  latestByCamera,
  selectedCameraId,
  onSelectCamera,
  tick,
}: CameraWallProps) {
  const [spotlightMode, setSpotlightMode] = useState(false);

  const spotlightCam = cameras.find((c) => c.camera_id === selectedCameraId) ?? cameras[0];
  const secondaryCams = cameras.filter((c) => c.camera_id !== spotlightCam?.camera_id);

  function renderFeedCard(cam: CameraSummary, compact = false) {
    const evt = latestByCamera[cam.camera_id];
    const severity = evt?.severity ?? cam.severity;
    const isSelected = selectedCameraId === cam.camera_id;
    const isThreat = severity === 'CRITICAL' || severity === 'HIGH';
    const trackCount = evt?.detections.length ?? cam.active_tracks;
    const latency = evt?.inference_ms ?? cam.last_inference_ms;

    return (
      <div
        key={cam.camera_id}
        onClick={() => onSelectCamera(cam.camera_id)}
        className={`group relative rounded-lg overflow-hidden cursor-pointer border bg-[#03060d] transition-all duration-200 ${
          isSelected
            ? 'border-cyan-400/80 shadow-[0_0_24px_rgba(34,211,238,0.18)]'
            : isThreat
              ? 'border-rose-500/45 hover:border-rose-400/80'
              : 'border-white/[0.08] hover:border-white/25'
        } ${compact ? 'h-[92px]' : 'h-full min-h-[165px]'}`}
      >
        <SmoothFeedImage
          cameraId={cam.camera_id}
          tick={tick}
          alt={`${cam.camera_id} live optical feed`}
          className="w-full h-full object-cover"
        />

        {/* Subtle HUD scanline & vignette */}
        <div className="absolute inset-0 scanline pointer-events-none" />
        <div className="absolute inset-0 bg-gradient-to-t from-[#03060d]/90 via-transparent to-[#03060d]/70 pointer-events-none" />
        {!compact && <CornerReticles threat={isThreat && isSelected} />}

        {/* Top Floating Glass Bar */}
        <div className="absolute top-2 inset-x-2 z-20 flex items-center justify-between gap-2 pointer-events-none">
          <div className="flex items-center gap-1.5 px-2 py-0.5 rounded bg-[#050912]/80 backdrop-blur-md border border-white/10 font-mono text-[10px]">
            <span className={`w-1.5 h-1.5 rounded-full ${isThreat ? 'bg-rose-400 animate-ping' : 'bg-cyan-400'}`} />
            <span className="text-cyan-200 font-semibold">{cam.camera_id}</span>
            {!compact && (
              <span className="text-slate-300 hidden 2xl:inline truncate max-w-[160px]">
                {cam.name}
              </span>
            )}
          </div>

          <div className="flex items-center gap-1.5 pointer-events-auto">
            <span
              className={`px-1.5 py-0.5 font-mono text-[9px] font-semibold rounded border backdrop-blur-md ${
                SEV_BADGE[severity] ?? SEV_BADGE.INFO
              }`}
            >
              {severity}
            </span>
            {!compact && (
              <button
                type="button"
                title={spotlightMode ? 'Exit Spotlight' : 'Spotlight Feed'}
                onClick={(e) => {
                  e.stopPropagation();
                  onSelectCamera(cam.camera_id);
                  setSpotlightMode((m) => !m);
                }}
                className="p-1 rounded bg-[#050912]/80 border border-white/10 text-slate-300 hover:text-cyan-200 hover:border-cyan-400/50 cursor-pointer"
              >
                {spotlightMode ? <Minimize2 className="w-3 h-3" /> : <Maximize2 className="w-3 h-3" />}
              </button>
            )}
          </div>
        </div>

        {/* Bottom Floating Telemetry Pill */}
        <div className="absolute bottom-2 inset-x-2 z-20 flex items-center justify-between gap-2 font-mono text-[10px] pointer-events-none">
          <div className="px-2 py-0.5 rounded bg-[#050912]/80 backdrop-blur-md border border-white/10 text-slate-300 flex items-center gap-2">
            <span>{cam.sector}</span>
            {!compact && evt?.alert_triggered && (
              <span className="text-rose-300 flex items-center gap-1 truncate max-w-[160px]">
                <ShieldAlert className="w-3 h-3 shrink-0" />
                INTRUSION
              </span>
            )}
          </div>

          <div className="px-2 py-0.5 rounded bg-[#050912]/80 backdrop-blur-md border border-white/10 flex items-center gap-2 tabular-nums">
            <span className="text-slate-300">
              TRK <strong className="text-white">{trackCount}</strong>
            </span>
            <span className="text-emerald-300 font-semibold">{latency.toFixed(0)}ms</span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <section className="hud-glass rounded-xl p-3 flex flex-col min-h-0 flex-1">
      <div className="flex items-center justify-between mb-2 shrink-0">
        <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.16em] text-slate-300 uppercase">
          <Radio className="w-3.5 h-3.5 text-cyan-400 animate-pulse" />
          <span>OPTICAL MATRIX ({cameras.length} LIVE SENSORS)</span>
        </div>

        <div className="flex items-center gap-2 font-mono text-[10px]">
          <span className="hidden md:inline text-slate-500">CLICK TO PIN GEO-HOMOGRAPHY</span>
          <button
            type="button"
            onClick={() => setSpotlightMode((m) => !m)}
            className="px-2 py-1 rounded bg-[#050a14] border border-white/[0.08] text-slate-300 hover:text-cyan-200 hover:border-cyan-400/40 flex items-center gap-1.5 cursor-pointer transition-colors"
          >
            <Grid2X2 className="w-3 h-3 text-cyan-400" />
            {spotlightMode ? '2x2 MATRIX' : 'SPOTLIGHT'}
          </button>
        </div>
      </div>

      {spotlightMode && spotlightCam ? (
        <div className="flex flex-col gap-2.5 flex-1 min-h-0">
          <div className="flex-1 min-h-0">{renderFeedCard(spotlightCam, false)}</div>
          <div className="grid grid-cols-3 gap-2 shrink-0">
            {secondaryCams.map((cam) => renderFeedCard(cam, true))}
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 flex-1 min-h-0">
          {cameras.map((cam) => renderFeedCard(cam, false))}
        </div>
      )}
    </section>
  );
}
