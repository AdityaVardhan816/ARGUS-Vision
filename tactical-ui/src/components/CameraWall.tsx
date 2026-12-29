import { Radio, Maximize2 } from 'lucide-react';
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
  CRITICAL: 'bg-rose-500/20 text-rose-300 border-rose-500/50',
  HIGH: 'bg-amber-500/20 text-amber-300 border-amber-500/50',
  MEDIUM: 'bg-sky-500/20 text-sky-300 border-sky-500/50',
  INFO: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/40',
};

export function CameraWall({
  cameras,
  latestByCamera,
  selectedCameraId,
  onSelectCamera,
  tick,
}: CameraWallProps) {
  return (
    <section className="bg-[#0a0f1a] border border-[#1a2233] rounded-lg p-3">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2 font-mono text-xs tracking-widest text-[#9BA3B4] uppercase">
          <Radio className="w-3.5 h-3.5 text-cyan-400 animate-pulse" />
          <span>// MULTI-FEED EDGE PERCEPTION MATRIX (4 STREAMS)</span>
        </div>
        <span className="font-mono text-[11px] text-[#7E8799]">
          CLICK CAMERA TO PIN GEO-SECTOR
        </span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
        {cameras.map((cam) => {
          const evt = latestByCamera[cam.camera_id];
          const severity = evt?.severity ?? cam.severity;
          const isSelected = selectedCameraId === cam.camera_id;
          return (
            <div
              key={cam.camera_id}
              onClick={() => onSelectCamera(cam.camera_id)}
              className={`group relative rounded border overflow-hidden cursor-pointer transition-all ${
                isSelected
                  ? 'border-cyan-400 ring-1 ring-cyan-400/40'
                  : 'border-[#1a2233] hover:border-[#3b4760]'
              } bg-[#050912]`}
            >
              <div className="px-3 py-1.5 bg-[#070b15] border-b border-[#1a2233] flex items-center justify-between font-mono text-[11px]">
                <div className="flex items-center gap-2">
                  <span className="text-cyan-300 font-semibold">{cam.camera_id}</span>
                  <span className="text-[#9BA3B4] truncate max-w-[160px]">{cam.name}</span>
                </div>
                <div className="flex items-center gap-2">
                  <span
                    className={`px-1.5 py-0.5 text-[10px] rounded border ${
                      SEV_BADGE[severity] ?? SEV_BADGE.INFO
                    }`}
                  >
                    {severity}
                  </span>
                  <Maximize2 className="w-3 h-3 text-[#6A7385] group-hover:text-cyan-300" />
                </div>
              </div>

              <div className="relative aspect-video bg-[#04070e]">
                <img
                  src={getSnapshotUrl(cam.camera_id, tick)}
                  alt={`${cam.camera_id} live feed`}
                  className="w-full h-full object-cover"
                />
                <div className="absolute inset-0 scanline pointer-events-none" />
              </div>

              <div className="px-3 py-1.5 bg-[#070b15] border-t border-[#1a2233] flex items-center justify-between font-mono text-[10px] text-[#8E96A8]">
                <span>SECTOR: {cam.sector}</span>
                <span>
                  TRACKS: <strong className="text-[#F2EFE6]">{evt?.detections.length ?? cam.active_tracks}</strong>
                </span>
                <span>
                  LATENCY:{' '}
                  <strong className="text-emerald-300">
                    {(evt?.inference_ms ?? cam.last_inference_ms).toFixed(1)} ms
                  </strong>
                </span>
              </div>
            </div>
          );
        })}
      </div>
    </section>
  );
}
