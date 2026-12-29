import { Compass } from 'lucide-react';
import type { CameraSummary, FrameInferenceEvent } from '../types';

interface GeoSituationMapProps {
  cameras: CameraSummary[];
  latestByCamera: Record<string, FrameInferenceEvent>;
  selectedCameraId: string;
  onSelectCamera: (id: string) => void;
}

// Project India theater lat/lng bounds to SVG [0..520, 0..340]
const MIN_LAT = 8.0;
const MAX_LAT = 37.5;
const MIN_LNG = 68.0;
const MAX_LNG = 95.0;

function projectIndia(lat: number, lng: number): { x: number; y: number } {
  const x = ((lng - MIN_LNG) / (MAX_LNG - MIN_LNG)) * 480 + 20;
  const y = (1 - (lat - MIN_LAT) / (MAX_LAT - MIN_LAT)) * 300 + 20;
  return { x, y };
}

export function GeoSituationMap({
  cameras,
  latestByCamera,
  selectedCameraId,
  onSelectCamera,
}: GeoSituationMapProps) {
  const selectedCam = cameras.find((c) => c.camera_id === selectedCameraId) ?? cameras[0];
  const selectedEvt = selectedCam ? latestByCamera[selectedCam.camera_id] : undefined;

  return (
    <section className="bg-[#0a0f1a] border border-[#1a2233] rounded-lg p-3 flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2 font-mono text-xs tracking-widest text-[#9BA3B4] uppercase">
          <Compass className="w-3.5 h-3.5 text-cyan-400" />
          <span>// GEOSPATIAL THEATRE &amp; SECTOR PROJECTION</span>
        </div>
        {selectedCam && (
          <span className="font-mono text-[11px] text-cyan-300">
            {selectedCam.camera_id} ({selectedCam.lat.toFixed(4)}°, {selectedCam.lng.toFixed(4)}°)
          </span>
        )}
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-3">
        {/* Theatre Sensor Constellation Map */}
        <div className="relative bg-[#050912] border border-[#1a2233] rounded overflow-hidden">
          <div className="px-2.5 py-1 border-b border-[#1a2233] font-mono text-[10px] text-[#7E8799] flex justify-between">
            <span>INDO-PACIFIC / INDIA SENSOR GRID</span>
            <span>WGS84</span>
          </div>
          <svg viewBox="0 0 520 340" className="w-full h-56 tactical-grid">
            {/* Simplified India tactical theater outline */}
            <polygon
              points="155,30 198,28 232,70 295,105 385,112 430,130 415,162 355,168 312,195 256,245 215,315 178,285 150,215 108,165 95,130 132,88"
              fill="rgba(14, 165, 233, 0.05)"
              stroke="rgba(56, 189, 248, 0.35)"
              strokeWidth="1.4"
            />
            {cameras.map((cam) => {
              const { x, y } = projectIndia(cam.lat, cam.lng);
              const evt = latestByCamera[cam.camera_id];
              const isSelected = cam.camera_id === selectedCameraId;
              const isCritical = evt?.severity === 'CRITICAL' || evt?.severity === 'HIGH';
              return (
                <g
                  key={cam.camera_id}
                  onClick={() => onSelectCamera(cam.camera_id)}
                  className="cursor-pointer"
                >
                  <circle
                    cx={x}
                    cy={y}
                    r={isSelected ? 18 : 12}
                    fill={isCritical ? 'rgba(244,63,94,0.12)' : 'rgba(34,211,238,0.12)'}
                    stroke={isCritical ? '#f43f5e' : '#22d3ee'}
                    strokeWidth={isSelected ? 1.8 : 1}
                    strokeDasharray="3 2"
                  />
                  <circle
                    cx={x}
                    cy={y}
                    r={4}
                    fill={isCritical ? '#fb7185' : '#22d3ee'}
                  />
                  <text
                    x={x + 10}
                    y={y + 4}
                    fill={isSelected ? '#F2EFE6' : '#9BA3B4'}
                    fontSize="10"
                    fontFamily="monospace"
                  >
                    {cam.camera_id}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        {/* Local Sector Homography Projection + Geofence View */}
        <div className="relative bg-[#050912] border border-[#1a2233] rounded overflow-hidden">
          <div className="px-2.5 py-1 border-b border-[#1a2233] font-mono text-[10px] text-[#7E8799] flex justify-between">
            <span>HOMOGRAPHY PROJECTION · {selectedCam?.sector ?? 'SECTOR'}</span>
            <span>GEOFENCE MONITOR</span>
          </div>
          <svg viewBox="0 0 320 220" className="w-full h-56 tactical-grid">
            {/* Restricted Geofence Polygon */}
            <rect
              x="75"
              y="55"
              width="170"
              height="100"
              fill="rgba(244, 63, 94, 0.08)"
              stroke="rgba(244, 63, 94, 0.55)"
              strokeWidth="1.2"
              strokeDasharray="5 3"
            />
            <text x="82" y="70" fill="#fda4af" fontSize="9" fontFamily="monospace">
              RESTRICTED PERIMETER ZONE
            </text>

            {(selectedEvt?.detections ?? []).map((det) => {
              const cx = ((det.bbox.x1 + det.bbox.x2) * 0.5 / 640) * 320;
              const cy = (det.bbox.y2 / 360) * 220;
              const color = det.geo.in_restricted_zone ? '#fb7185' : '#22d3ee';
              return (
                <g key={det.track_id}>
                  <circle cx={cx} cy={cy} r={5} fill={color} />
                  <circle
                    cx={cx}
                    cy={cy}
                    r={11}
                    fill="none"
                    stroke={color}
                    strokeWidth="1"
                    opacity={0.6}
                  />
                  <text
                    x={cx + 8}
                    y={cy - 4}
                    fill="#F2EFE6"
                    fontSize="8.5"
                    fontFamily="monospace"
                  >
                    T{det.track_id} {det.attribute_label}
                  </text>
                  <text
                    x={cx + 8}
                    y={cy + 7}
                    fill="#8E96A8"
                    fontSize="7.5"
                    fontFamily="monospace"
                  >
                    {det.geo.lat.toFixed(4)},{det.geo.lng.toFixed(4)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    </section>
  );
}
