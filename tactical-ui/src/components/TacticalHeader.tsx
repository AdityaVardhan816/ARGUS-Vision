import { useEffect, useState } from 'react';
import { Activity, Eye, ShieldAlert, Cpu } from 'lucide-react';
import type { ControlPlaneStats } from '../types';

interface TacticalHeaderProps {
  stats: ControlPlaneStats | null;
  sseConnected: boolean;
  activeTab: 'ops' | 'lab';
  onTabChange: (tab: 'ops' | 'lab') => void;
}

export function TacticalHeader({
  stats,
  sseConnected,
  activeTab,
  onTabChange,
}: TacticalHeaderProps) {
  const [utcTime, setUtcTime] = useState('--:--:--');

  useEffect(() => {
    const tick = () => {
      const now = new Date();
      setUtcTime(now.toISOString().slice(11, 19));
    };
    tick();
    const id = setInterval(tick, 1000);
    return () => clearInterval(id);
  }, []);

  return (
    <header className="border-b border-[#1a2233] bg-[#070b15]/95 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-[1600px] mx-auto px-4 py-3 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded border border-cyan-400/40 bg-cyan-500/10 flex items-center justify-center">
              <Eye className="w-4 h-4 text-cyan-300" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-mono text-sm font-semibold tracking-[0.2em] text-[#F2EFE6]">
                  ARGUS // VISION
                </span>
                <span
                  className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[10px] font-mono uppercase rounded border ${
                    sseConnected
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                      : 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                  }`}
                >
                  <span
                    className={`w-1.5 h-1.5 rounded-full ${
                      sseConnected ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
                    }`}
                  />
                  {sseConnected ? 'KAFKA/SSE LIVE' : 'POLLING'}
                </span>
              </div>
              <p className="text-[11px] font-mono text-[#7E8799]">
                MULTI-FEED ISR PERCEPTION · KALMAN-IOU TRACKING · GEO-PINNING
              </p>
            </div>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
          <div className="px-3 py-1.5 bg-[#0a0f1a] border border-[#1a2233] rounded flex items-center gap-2">
            <Activity className="w-3.5 h-3.5 text-cyan-400" />
            <span className="text-[#7E8799]">SENSORS</span>
            <span className="text-[#F2EFE6] font-semibold">
              {stats?.active_cameras ?? 4}
            </span>
          </div>
          <div className="px-3 py-1.5 bg-[#0a0f1a] border border-[#1a2233] rounded flex items-center gap-2">
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            <span className="text-[#7E8799]">AVG LATENCY</span>
            <span className="text-emerald-300 font-semibold">
              {stats ? `${stats.avg_inference_ms.toFixed(1)} ms` : '--'}
            </span>
          </div>
          <div className="px-3 py-1.5 bg-[#0a0f1a] border border-[#1a2233] rounded flex items-center gap-2">
            <ShieldAlert className="w-3.5 h-3.5 text-rose-400" />
            <span className="text-[#7E8799]">OPEN ALERTS</span>
            <span className="text-rose-300 font-semibold">
              {stats?.open_alerts ?? 0}
            </span>
          </div>

          <div className="flex border border-[#1a2233] rounded overflow-hidden">
            <button
              type="button"
              onClick={() => onTabChange('ops')}
              className={`px-3 py-1.5 text-[11px] tracking-wider transition-colors cursor-pointer ${
                activeTab === 'ops'
                  ? 'bg-[#F2EFE6] text-[#050912] font-semibold'
                  : 'bg-[#0a0f1a] text-[#9BA3B4] hover:text-[#F2EFE6]'
              }`}
            >
              LIVE OPS HUD
            </button>
            <button
              type="button"
              onClick={() => onTabChange('lab')}
              className={`px-3 py-1.5 text-[11px] tracking-wider transition-colors cursor-pointer ${
                activeTab === 'lab'
                  ? 'bg-[#F2EFE6] text-[#050912] font-semibold'
                  : 'bg-[#0a0f1a] text-[#9BA3B4] hover:text-[#F2EFE6]'
              }`}
            >
              INFERENCE LAB
            </button>
          </div>

          <div className="pl-2 border-l border-[#1a2233] text-right">
            <div className="text-[10px] text-[#7E8799]">UTC</div>
            <div className="text-sm font-semibold text-cyan-300">{utcTime}</div>
          </div>
        </div>
      </div>
    </header>
  );
}
