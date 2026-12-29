import { Activity, Crosshair } from 'lucide-react';
import { motion } from 'framer-motion';
import type { ControlPlaneStats, FrameInferenceEvent } from '../types';

interface TelemetryStripProps {
  latencyHistory: number[];
  latestByCamera: Record<string, FrameInferenceEvent>;
  stats: ControlPlaneStats | null;
}

const TAXONOMY_ORDER = [
  { key: 'uav_drone', label: 'UAV', barClass: 'bg-rose-400' },
  { key: 'tactical_vehicle', label: 'TACTICAL', barClass: 'bg-amber-400' },
  { key: 'truck_cargo', label: 'CARGO', barClass: 'bg-cyan-400' },
  { key: 'vehicle', label: 'VEHICLE', barClass: 'bg-sky-400' },
  { key: 'two_wheeler', label: '2-WHEEL', barClass: 'bg-indigo-400' },
  { key: 'person', label: 'PERSON', barClass: 'bg-emerald-400' },
];

export function TelemetryStrip({ latencyHistory, latestByCamera, stats }: TelemetryStripProps) {
  const counts: Record<string, number> = {};
  let totalActiveTracks = 0;

  Object.values(latestByCamera).forEach((evt) => {
    evt.detections.forEach((d) => {
      const cls = d.attribute_label || d.label;
      counts[cls] = (counts[cls] ?? 0) + 1;
      totalActiveTracks += 1;
    });
  });

  // Build SVG sparkline path across last N samples
  const pts = latencyHistory.length > 1 ? latencyHistory : [80, 95, 88, 102, 91];
  const maxVal = Math.max(250, ...pts);
  const w = 220;
  const h = 44;
  const coords = pts.map((v, i) => {
    const x = (i / Math.max(1, pts.length - 1)) * w;
    const y = h - Math.min(1, v / maxVal) * (h - 6) - 3;
    return [x, y] as const;
  });
  const linePath = coords.map(([x, y], i) => `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`).join(' ');
  const areaPath = `${linePath} L${w},${h} L0,${h} Z`;
  const latestLat = pts[pts.length - 1];

  return (
    <section className="hud-glass rounded-xl p-3 shrink-0 flex flex-col gap-2.5">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-2 font-mono text-[10px] tracking-[0.16em] text-slate-300 uppercase">
          <Activity className="w-3.5 h-3.5 text-cyan-400" />
          <span>PIPELINE WAVEFORM</span>
        </div>
        <div className="flex items-center gap-2 font-mono text-[10px]">
          <span className="text-slate-400">THROUGHPUT</span>
          <span className="text-cyan-300 font-semibold tabular-nums">
            {stats ? `${stats.avg_fps.toFixed(1)} FPS` : '--'}
          </span>
        </div>
      </div>

      {/* Animated SVG Area Sparkline */}
      <div className="flex items-center gap-3 bg-[#040812]/80 border border-white/[0.06] rounded-lg px-2.5 py-2">
        <svg viewBox={`0 0 ${w} ${h}`} className="flex-1 h-10 overflow-visible">
          <defs>
            <linearGradient id="spark-grad" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#22d3ee" stopOpacity="0.38" />
              <stop offset="100%" stopColor="#22d3ee" stopOpacity="0.0" />
            </linearGradient>
          </defs>
          <path d={areaPath} fill="url(#spark-grad)" />
          <path d={linePath} fill="none" stroke="#22d3ee" strokeWidth="1.6" strokeLinejoin="round" />
          {coords.length > 0 && (
            <circle
              cx={coords[coords.length - 1][0]}
              cy={coords[coords.length - 1][1]}
              r="3"
              fill="#67e8f9"
            />
          )}
        </svg>
        <div className="text-right font-mono shrink-0">
          <div className="text-[9px] text-slate-500">E2E MEAN</div>
          <div className="text-sm font-bold text-emerald-300 tabular-nums">
            {latestLat.toFixed(0)} <span className="text-[10px] font-normal text-slate-400">ms</span>
          </div>
        </div>
      </div>

      {/* Class Distribution Bars */}
      <div className="grid grid-cols-3 gap-1.5">
        {TAXONOMY_ORDER.map((item) => {
          const val = counts[item.key] ?? 0;
          const pct = totalActiveTracks > 0 ? Math.min(100, (val / totalActiveTracks) * 100) : 0;
          return (
            <div
              key={item.key}
              className="px-2 py-1 rounded bg-[#050a14] border border-white/[0.05] flex flex-col gap-1"
            >
              <div className="flex items-center justify-between font-mono text-[9px]">
                <span className="text-slate-400">{item.label}</span>
                <span className="text-white font-semibold tabular-nums">{val}</span>
              </div>
              <div className="h-1 w-full bg-slate-800/80 rounded-full overflow-hidden">
                <motion.div
                  initial={false}
                  animate={{ width: `${Math.max(val > 0 ? 14 : 0, pct)}%` }}
                  transition={{ type: 'spring', stiffness: 220, damping: 24 }}
                  className={`h-full rounded-full ${item.barClass}`}
                />
              </div>
            </div>
          );
        })}
      </div>

      <div className="flex items-center justify-between font-mono text-[9px] text-slate-500 pt-0.5">
        <span className="flex items-center gap-1">
          <Crosshair className="w-3 h-3 text-cyan-400/70" />
          ACTIVE TRACKS: <strong className="text-slate-200">{totalActiveTracks}</strong>
        </span>
        <span>EVENTS: {stats?.total_detections ?? 0}</span>
      </div>
    </section>
  );
}
