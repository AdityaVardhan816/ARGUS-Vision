import { useState } from 'react';
import { motion } from 'framer-motion';
import { Compass, Crosshair, ShieldAlert } from 'lucide-react';
import { buildIndiaSvgPath, projectIndiaPoint } from '../data/indiaBoundary';
import type { CameraSummary, FrameInferenceEvent, TrackedDetection } from '../types';

interface GeoSituationMapProps {
  cameras: CameraSummary[];
  latestByCamera: Record<string, FrameInferenceEvent>;
  selectedCameraId: string;
  onSelectCamera: (id: string) => void;
  expanded?: boolean;
}

const INDIA_PATH = buildIndiaSvgPath(520, 340, 20);

/** Pick up to 3 non-overlapping priority detections to label cleanly on the homography plot */
function selectCleanLabels(detections: TrackedDetection[]): Array<{
  det: TrackedDetection;
  cx: number;
  cy: number;
}> {
  const ranked = [...detections]
    .sort((a, b) => {
      const zoneDiff = Number(b.geo.in_restricted_zone) - Number(a.geo.in_restricted_zone);
      if (zoneDiff !== 0) return zoneDiff;
      return b.confidence - a.confidence;
    })
    .map((det) => ({
      det,
      cx: Math.max(16, Math.min(296, ((det.bbox.x1 + det.bbox.x2) * 0.5 / 640) * 320)),
      cy: Math.max(20, Math.min(198, (det.bbox.y2 / 360) * 220)),
    }));

  const placedRects: Array<{ x1: number; y1: number; x2: number; y2: number }> = [];
  const chosen: typeof ranked = [];
  for (const item of ranked) {
    const lx1 = item.cx > 215 ? item.cx - 80 : item.cx + 8;
    const ly1 = item.cy < 28 ? item.cy + 2 : item.cy - 16;
    const lx2 = lx1 + 78;
    const ly2 = ly1 + 16;
    const collides = placedRects.some(
      (r) => !(lx2 < r.x1 || lx1 > r.x2 || ly2 < r.y1 || ly1 > r.y2),
    );
    if (!collides) {
      placedRects.push({ x1: lx1, y1: ly1, x2: lx2, y2: ly2 });
      chosen.push(item);
    }
    if (chosen.length >= 3) break;
  }
  return chosen;
}

export function GeoSituationMap({
  cameras,
  latestByCamera,
  selectedCameraId,
  onSelectCamera,
  expanded = false,
}: GeoSituationMapProps) {
  const [hoveredTrackId, setHoveredTrackId] = useState<number | null>(null);

  const selectedCam = cameras.find((c) => c.camera_id === selectedCameraId) ?? cameras[0];
  const selectedEvt = selectedCam ? latestByCamera[selectedCam.camera_id] : undefined;
  const detections = selectedEvt?.detections ?? [];
  const inZoneCount = detections.filter((d) => d.geo.in_restricted_zone).length;
  const labeledTracks = selectCleanLabels(detections);
  const labeledIds = new Set(labeledTracks.map((l) => l.det.track_id));
  const hoveredDet = detections.find((d) => d.track_id === hoveredTrackId);

  const radarPoint = selectedCam
    ? projectIndiaPoint(selectedCam.lat, selectedCam.lng, 520, 340, 20)
    : { x: 240, y: 170 };

  const panelHeightClass = expanded ? 'h-[430px]' : 'h-[214px]';

  return (
    <section
      className={`hud-glass rounded-xl p-3 flex flex-col gap-2.5 ${expanded ? 'w-full' : 'shrink-0'}`}
    >
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.16em] text-slate-300 uppercase">
          <Compass className="w-3.5 h-3.5 text-cyan-400" />
          <span>GEOSPATIAL THEATER &amp; PLANAR HOMOGRAPHY</span>
        </div>

        <div className="flex items-center gap-3 font-mono text-[10px]">
          {inZoneCount > 0 && (
            <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-rose-500/20 border border-rose-400/50 text-rose-200 animate-pulse">
              <ShieldAlert className="w-3 h-3" />
              {inZoneCount} IN PERIMETER
            </span>
          )}
          {selectedCam && (
            <span className="text-cyan-300 tabular-nums">
              {selectedCam.camera_id} ({selectedCam.lat.toFixed(4)}°, {selectedCam.lng.toFixed(4)}°)
            </span>
          )}
        </div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5">
        {/* Panel 1: Accurate India Sensor Radar + Rotating Sweep Cone */}
        <div className="relative bg-[#040812] border border-white/[0.07] rounded-lg overflow-hidden">
          <div className="px-2.5 py-1 bg-[#060c18]/90 border-b border-white/[0.06] font-mono text-[10px] text-slate-400 flex justify-between">
            <span>INDIA THEATER RADAR GRID</span>
            <span className="text-cyan-400/80">WGS84 · LIVE</span>
          </div>

          <div className={`relative w-full ${panelHeightClass} tactical-grid overflow-hidden`}>
            {/* Rotating CSS Radar Sweep centered on selected sensor */}
            <div
              className="pointer-events-none absolute w-[460px] h-[460px] -ml-[230px] -mt-[230px] rounded-full opacity-65 animate-radar-sweep"
              style={{
                left: `${(radarPoint.x / 520) * 100}%`,
                top: `${(radarPoint.y / 340) * 100}%`,
                background:
                  'conic-gradient(from 0deg, rgba(34,211,238,0.22) 0deg, rgba(34,211,238,0.03) 42deg, transparent 70deg)',
              }}
            />

            <svg viewBox="0 0 520 340" className="relative z-10 w-full h-full">
              <defs>
                <radialGradient id="india-fill" cx="45%" cy="45%" r="60%">
                  <stop offset="0%" stopColor="rgba(14, 165, 233, 0.14)" />
                  <stop offset="100%" stopColor="rgba(14, 165, 233, 0.03)" />
                </radialGradient>
              </defs>

              {/* Concentric Range Rings */}
              {[50, 105, 165].map((r) => (
                <circle
                  key={r}
                  cx={radarPoint.x}
                  cy={radarPoint.y}
                  r={r}
                  fill="none"
                  stroke="rgba(56, 189, 248, 0.14)"
                  strokeWidth="0.9"
                  strokeDasharray="3 4"
                />
              ))}

              {/* Precision WGS84 India Coastline & Borders */}
              <path
                d={INDIA_PATH}
                fill="url(#india-fill)"
                stroke="rgba(56, 189, 248, 0.48)"
                strokeWidth="1.35"
                strokeLinejoin="round"
              />

              {/* Interactive Camera Nodes */}
              {cameras.map((cam) => {
                const { x, y } = projectIndiaPoint(cam.lat, cam.lng, 520, 340, 20);
                const evt = latestByCamera[cam.camera_id];
                const isSelected = cam.camera_id === selectedCameraId;
                const isThreat = evt?.severity === 'CRITICAL' || evt?.severity === 'HIGH';
                const nodeColor = isThreat ? '#fb7185' : '#22d3ee';
                const labelOffsetX = cam.camera_id === 'CAM-MUM-03' ? -78 : 11;

                return (
                  <g
                    key={cam.camera_id}
                    onClick={() => onSelectCamera(cam.camera_id)}
                    className="cursor-pointer"
                  >
                    {isThreat && (
                      <motion.circle
                        cx={x}
                        cy={y}
                        r={10}
                        fill="none"
                        stroke="#f43f5e"
                        strokeWidth="1.2"
                        animate={{ r: [7, 22], opacity: [0.85, 0] }}
                        transition={{ repeat: Infinity, duration: 2, ease: 'easeOut' }}
                      />
                    )}
                    <circle
                      cx={x}
                      cy={y}
                      r={isSelected ? 13 : 8}
                      fill={isThreat ? 'rgba(244,63,94,0.16)' : 'rgba(34,211,238,0.14)'}
                      stroke={nodeColor}
                      strokeWidth={isSelected ? 1.8 : 1}
                    />
                    <circle cx={x} cy={y} r={3.5} fill={nodeColor} />
                    <text
                      x={x + labelOffsetX}
                      y={y + 4}
                      fill={isSelected ? '#ffffff' : '#94a3b8'}
                      fontSize="10"
                      fontWeight={isSelected ? '700' : '500'}
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {cam.camera_id}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
        </div>

        {/* Panel 2: Local Planar Homography & Perimeter Fence Radar */}
        <div className="relative bg-[#040812] border border-white/[0.07] rounded-lg overflow-hidden">
          <div className="px-2.5 py-1 bg-[#060c18]/90 border-b border-white/[0.06] font-mono text-[10px] text-slate-400 flex justify-between">
            <span>HOMOGRAPHY · {selectedCam?.sector ?? 'SECTOR'}</span>
            <span className="text-slate-300 tabular-nums">{detections.length} TRACKS</span>
          </div>

          <div className={`relative w-full ${panelHeightClass} tactical-grid overflow-hidden`}>
            <svg viewBox="0 0 320 220" className="w-full h-full">
              {/* Optical Frustum Cone Lines */}
              <polygon
                points="160,218 22,22 298,22"
                fill="rgba(34, 211, 238, 0.035)"
                stroke="rgba(34, 211, 238, 0.14)"
                strokeWidth="0.9"
                strokeDasharray="4 4"
              />

              {/* Pulsing Restricted Perimeter Geofence */}
              <motion.rect
                x="72"
                y="54"
                width="176"
                height="102"
                rx="4"
                fill="rgba(244, 63, 94, 0.08)"
                stroke="rgba(244, 63, 94, 0.65)"
                strokeWidth="1.25"
                strokeDasharray="6 3"
                animate={{ strokeOpacity: [0.45, 0.95, 0.45] }}
                transition={{ repeat: Infinity, duration: 2.8, ease: 'easeInOut' }}
              />
              <text
                x="80"
                y="67"
                fill="#fda4af"
                fontSize="8"
                fontFamily="JetBrains Mono, monospace"
                letterSpacing="0.8"
              >
                RESTRICTED PERIMETER ZONE
              </text>

              {/* Projected Target Dots + Velocity Vectors with smooth GPU CSS transition */}
              {detections.map((det) => {
                const cx = Math.max(12, Math.min(308, ((det.bbox.x1 + det.bbox.x2) * 0.5 / 640) * 320));
                const cy = Math.max(14, Math.min(204, (det.bbox.y2 / 360) * 220));
                const vx = Math.max(-22, Math.min(22, det.velocity_px_s[0] * 0.18));
                const vy = Math.max(-18, Math.min(18, det.velocity_px_s[1] * 0.18));
                const color = det.geo.in_restricted_zone ? '#fb7185' : '#22d3ee';
                const showLabel = labeledIds.has(det.track_id) || hoveredTrackId === det.track_id;

                return (
                  <g
                    key={det.track_id}
                    style={{
                      transform: `translate(${cx.toFixed(1)}px, ${cy.toFixed(1)}px)`,
                      transition: 'transform 260ms ease-out',
                    }}
                    onMouseEnter={() => setHoveredTrackId(det.track_id)}
                    onMouseLeave={() => setHoveredTrackId(null)}
                    className="cursor-pointer"
                  >
                    {(Math.abs(vx) > 2 || Math.abs(vy) > 2) && (
                      <line
                        x1={0}
                        y1={0}
                        x2={vx}
                        y2={vy}
                        stroke={color}
                        strokeWidth="1.2"
                        strokeOpacity="0.85"
                      />
                    )}
                    <circle
                      cx={0}
                      cy={0}
                      r={showLabel ? 9 : 6.5}
                      fill="none"
                      stroke={color}
                      strokeWidth="0.9"
                      strokeOpacity="0.55"
                    />
                    <circle cx={0} cy={0} r={3.8} fill={color} />

                    {showLabel && (
                      <g transform={`translate(${cx > 215 ? -76 : 8}, ${cy < 28 ? 10 : -8})`}>
                        <rect
                          x={-2}
                          y={-9}
                          width={74}
                          height={13}
                          rx={2.5}
                          fill="rgba(4, 8, 18, 0.86)"
                          stroke={det.geo.in_restricted_zone ? 'rgba(251,113,133,0.5)' : 'rgba(34,211,238,0.4)'}
                          strokeWidth="0.7"
                        />
                        <text
                          x={2}
                          y={0}
                          fill="#f8fafc"
                          fontSize="7.5"
                          fontFamily="JetBrains Mono, monospace"
                        >
                          T{det.track_id} {det.attribute_label.slice(0, 9)}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}
            </svg>

            {/* Hover Precision Coordinate Pill */}
            {hoveredDet && (
              <div className="absolute bottom-2 left-2 right-2 px-2.5 py-1 rounded bg-[#050912]/90 border border-cyan-400/35 font-mono text-[9.5px] text-slate-200 flex items-center justify-between pointer-events-none">
                <span className="flex items-center gap-1.5">
                  <Crosshair className="w-3 h-3 text-cyan-400" />
                  T{hoveredDet.track_id} · {hoveredDet.attribute_label}
                </span>
                <span className="text-cyan-300 tabular-nums">
                  {hoveredDet.geo.lat.toFixed(5)}°, {hoveredDet.geo.lng.toFixed(5)}°
                </span>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Expanded Geo Theater Live Track Table */}
      {expanded && (
        <div className="bg-[#040812] border border-white/[0.07] rounded-lg overflow-hidden">
          <div className="px-3 py-1.5 bg-[#060c18] border-b border-white/[0.06] font-mono text-[10px] text-slate-400 flex justify-between">
            <span>PROJECTED TARGET ROSTER · {selectedCam?.camera_id}</span>
            <span>WGS84 + KALMAN VELOCITY</span>
          </div>
          <div className="max-h-56 overflow-y-auto hud-scroll">
            <table className="w-full text-left font-mono text-[11px]">
              <thead className="text-[10px] text-slate-500 border-b border-white/[0.05] bg-[#050912]">
                <tr>
                  <th className="py-1.5 px-3">TRACK</th>
                  <th className="py-1.5 px-3">CLASS</th>
                  <th className="py-1.5 px-3">LATITUDE</th>
                  <th className="py-1.5 px-3">LONGITUDE</th>
                  <th className="py-1.5 px-3">VEL (px/s)</th>
                  <th className="py-1.5 px-3">PERIMETER</th>
                </tr>
              </thead>
              <tbody>
                {detections.map((d) => (
                  <tr key={d.track_id} className="border-b border-white/[0.04] text-slate-300">
                    <td className="py-1.5 px-3 text-cyan-300">T{d.track_id}</td>
                    <td className="py-1.5 px-3">{d.attribute_label}</td>
                    <td className="py-1.5 px-3 tabular-nums">{d.geo.lat.toFixed(6)}</td>
                    <td className="py-1.5 px-3 tabular-nums">{d.geo.lng.toFixed(6)}</td>
                    <td className="py-1.5 px-3 tabular-nums">
                      ({d.velocity_px_s[0].toFixed(1)}, {d.velocity_px_s[1].toFixed(1)})
                    </td>
                    <td className="py-1.5 px-3">
                      <span
                        className={`px-1.5 py-0.5 text-[9px] rounded ${
                          d.geo.in_restricted_zone
                            ? 'bg-rose-500/20 text-rose-300'
                            : 'bg-slate-800 text-slate-400'
                        }`}
                      >
                        {d.geo.in_restricted_zone ? 'INSIDE FENCE' : 'CORRIDOR'}
                      </span>
                    </td>
                  </tr>
                ))}
                {detections.length === 0 && (
                  <tr>
                    <td colSpan={6} className="py-4 text-center text-slate-500">
                      Awaiting active targets on {selectedCam?.camera_id}...
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </section>
  );
}
