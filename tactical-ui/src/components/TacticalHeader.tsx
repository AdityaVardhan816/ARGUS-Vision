import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Activity, Cpu, Eye, Globe2, Radio, RotateCcw, ShieldAlert } from 'lucide-react';
import type { ControlPlaneStats } from '../types';

export type WorkspaceTab = 'ops' | 'geo' | 'lab';

interface TacticalHeaderProps {
  stats: ControlPlaneStats | null;
  sseConnected: boolean;
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  onReplayBoot?: () => void;
}

const TABS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'ops', label: 'C2 COCKPIT' },
  { id: 'geo', label: 'GEO THEATER' },
  { id: 'lab', label: 'INFERENCE LAB' },
];

export function TacticalHeader({
  stats,
  sseConnected,
  activeTab,
  onTabChange,
  onReplayBoot,
}: TacticalHeaderProps) {
  const [utcTime, setUtcTime] = useState('--:--:--');

  useEffect(() => {
    const tick = () => {
      setUtcTime(new Date().toISOString().slice(11, 19));
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <header className="h-[56px] shrink-0 border-b border-white/[0.08] bg-[#060b16]/90 backdrop-blur-xl sticky top-0 z-40 px-4 flex items-center justify-between gap-4">
      {/* Brand + Encrypted Datalink Indicator */}
      <div className="flex items-center gap-3 min-w-0">
        <div className="relative w-9 h-9 rounded-lg border border-cyan-400/35 bg-cyan-500/10 flex items-center justify-center shrink-0">
          <motion.span
            animate={{ rotate: 360 }}
            transition={{ repeat: Infinity, duration: 12, ease: 'linear' }}
            className="absolute inset-0.5 rounded-md border border-dashed border-cyan-400/30 pointer-events-none"
          />
          <Eye className="w-4 h-4 text-cyan-300" />
        </div>

        <div className="min-w-0">
          <div className="flex items-center gap-2.5">
            <span className="font-display text-sm font-bold tracking-[0.22em] text-white">
              ARGUS // VISION
            </span>
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[10px] font-mono uppercase rounded-full border ${
                sseConnected
                  ? 'border-emerald-400/35 bg-emerald-500/10 text-emerald-300'
                  : 'border-amber-400/35 bg-amber-500/10 text-amber-300'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  sseConnected ? 'bg-emerald-400 animate-ping' : 'bg-amber-400 animate-pulse'
                }`}
              />
              {sseConnected ? 'KAFKA · SSE LIVE' : 'SYNCING'}
            </span>
          </div>
          <p className="hidden 2xl:block text-[10px] font-mono tracking-wider text-slate-400 whitespace-nowrap">
            KAGGLE + VISDRONE ONNX · KALMAN-IOU · HOMOGRAPHY C2
          </p>
        </div>
      </div>

      {/* Center: Framer Motion Segmented Workspace Pill */}
      <nav
        aria-label="Workspace Navigation"
        className="flex items-center p-1 rounded-lg bg-[#04070f] border border-white/[0.08] shrink-0"
      >
        {TABS.map((tab) => {
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              type="button"
              onClick={() => onTabChange(tab.id)}
              className={`relative px-3 py-1.5 text-[11px] font-mono tracking-wider rounded-md whitespace-nowrap transition-colors cursor-pointer ${
                isActive ? 'text-[#04070f] font-semibold' : 'text-slate-400 hover:text-slate-100'
              }`}
            >
              {isActive && (
                <motion.span
                  layoutId="argus-active-tab"
                  transition={{ type: 'spring', stiffness: 420, damping: 32 }}
                  className="absolute inset-0 rounded-md bg-gradient-to-r from-cyan-300 to-sky-200 shadow-[0_0_16px_rgba(34,211,238,0.35)]"
                />
              )}
              <span className="relative z-10 flex items-center gap-1.5">
                {tab.id === 'ops' && <Radio className="w-3 h-3" />}
                {tab.id === 'geo' && <Globe2 className="w-3 h-3" />}
                {tab.id === 'lab' && <Cpu className="w-3 h-3" />}
                {tab.label}
              </span>
            </button>
          );
        })}
      </nav>

      {/* Right: Compact KPI Strip + UTC Chronometer */}
      <div className="flex items-center gap-2 font-mono text-[11px] shrink-0 whitespace-nowrap">
        <div className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0a1120] border border-white/[0.07]">
          <Activity className="w-3.5 h-3.5 text-cyan-400" />
          <span className="text-slate-400">SENSORS</span>
          <span className="text-white font-semibold">{stats?.active_cameras ?? 4}</span>
        </div>

        <div className="hidden sm:flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-[#0a1120] border border-white/[0.07]">
          <Cpu className="w-3.5 h-3.5 text-emerald-400" />
          <span className="text-slate-400">LATENCY</span>
          <span className="text-emerald-300 font-semibold tabular-nums">
            {stats ? `${stats.avg_inference_ms.toFixed(0)} ms` : '--'}
          </span>
        </div>

        <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-rose-950/25 border border-rose-500/30">
          <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
          <span className="text-rose-200/80 hidden xl:inline">ALERTS</span>
          <span className="text-rose-300 font-bold tabular-nums">{stats?.open_alerts ?? 0}</span>
        </div>

        {onReplayBoot && (
          <button
            type="button"
            onClick={onReplayBoot}
            title="Replay HUD Telemetry Check"
            className="hidden lg:flex items-center justify-center w-7 h-7 rounded-md bg-[#0a1120] border border-white/[0.07] text-slate-400 hover:text-cyan-300 hover:border-cyan-400/40 transition-colors cursor-pointer"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
        )}

        <div className="pl-2.5 border-l border-white/[0.08] text-right leading-tight">
          <div className="text-[9px] text-slate-500 tracking-widest">UTC ZULU</div>
          <div className="text-xs font-semibold text-cyan-300 tabular-nums">{utcTime}</div>
        </div>
      </div>
    </header>
  );
}
