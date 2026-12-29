import { useState } from 'react';
import { motion } from 'framer-motion';
import { AlertTriangle, CheckCircle2, Pause, Play, Shield, XCircle } from 'lucide-react';
import { triageAlert } from '../api/client';
import type { TacticalAlert, TriageStatus } from '../types';

interface AlertTriageFeedProps {
  alerts: TacticalAlert[];
  onAlertUpdated: (updated: TacticalAlert) => void;
}

const SEV_ACCENT: Record<string, string> = {
  CRITICAL: 'border-l-rose-500 bg-rose-950/20',
  HIGH: 'border-l-amber-400 bg-amber-950/15',
  MEDIUM: 'border-l-sky-400 bg-sky-950/15',
  INFO: 'border-l-emerald-400 bg-emerald-950/10',
};

const STATUS_BADGE: Record<string, string> = {
  OPEN: 'text-rose-200 border-rose-500/35 bg-rose-500/10',
  ACKNOWLEDGED: 'text-emerald-200 border-emerald-500/35 bg-emerald-500/10',
  ESCALATED: 'text-amber-200 border-amber-500/40 bg-amber-500/15',
  DISMISSED: 'text-slate-400 border-slate-600/40 bg-slate-800/40',
};

export function AlertTriageFeed({ alerts, onAlertUpdated }: AlertTriageFeedProps) {
  const [filter, setFilter] = useState<'ALL' | TriageStatus>('ALL');
  const [busyId, setBusyId] = useState<string | null>(null);
  const [hoverLocked, setHoverLocked] = useState(false);
  const [manualPaused, setManualPaused] = useState(false);
  const [frozenSnapshot, setFrozenSnapshot] = useState<TacticalAlert[] | null>(null);

  const isQueueFrozen = hoverLocked || manualPaused;
  const displayedSource = isQueueFrozen && frozenSnapshot ? frozenSnapshot : alerts;

  const bufferedCount =
    isQueueFrozen && frozenSnapshot
      ? alerts.filter((a) => !frozenSnapshot.some((f) => f.alert_id === a.alert_id)).length
      : 0;

  const visible =
    filter === 'ALL' ? displayedSource : displayedSource.filter((a) => a.status === filter);

  function lockQueueSnapshot() {
    if (!frozenSnapshot) {
      setFrozenSnapshot(alerts);
    }
  }

  function unlockQueueIfUnpaused(nextManualPaused: boolean, nextHover: boolean) {
    if (!nextManualPaused && !nextHover) {
      setFrozenSnapshot(null);
    }
  }

  async function handleAction(alertId: string, action: Exclude<TriageStatus, 'OPEN'>) {
    setBusyId(alertId);
    try {
      const updated = await triageAlert(alertId, action, `Operator ${action.toLowerCase()} via ARGUS HUD`);
      onAlertUpdated(updated);
      setFrozenSnapshot((prev) =>
        prev ? prev.map((a) => (a.alert_id === updated.alert_id ? updated : a)) : null,
      );
    } finally {
      setBusyId(null);
    }
  }

  return (
    <aside
      onMouseEnter={() => {
        setHoverLocked(true);
        lockQueueSnapshot();
      }}
      onMouseLeave={() => {
        setHoverLocked(false);
        unlockQueueIfUnpaused(manualPaused, false);
      }}
      className="hud-glass rounded-xl p-3 flex flex-col flex-1 min-h-0"
    >
      <div className="flex items-center justify-between gap-2 mb-2 shrink-0">
        <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.16em] text-slate-300 uppercase">
          <Shield className="w-3.5 h-3.5 text-rose-400" />
          <span>OPERATOR TRIAGE</span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => {
              const next = !manualPaused;
              setManualPaused(next);
              if (next) {
                lockQueueSnapshot();
              } else {
                unlockQueueIfUnpaused(false, hoverLocked);
              }
            }}
            className={`px-2 py-0.5 rounded font-mono text-[9.5px] border flex items-center gap-1 cursor-pointer transition-colors ${
              isQueueFrozen
                ? 'border-amber-400/50 bg-amber-500/15 text-amber-200'
                : 'border-white/10 bg-[#050a14] text-slate-400 hover:text-white'
            }`}
          >
            {isQueueFrozen ? <Play className="w-2.5 h-2.5" /> : <Pause className="w-2.5 h-2.5" />}
            {isQueueFrozen ? 'QUEUE LOCKED' : 'LIVE'}
          </button>
          <span className="font-mono text-[10px] text-slate-500 tabular-nums">{alerts.length}</span>
        </div>
      </div>

      {/* Filter Tabs */}
      <div className="grid grid-cols-4 gap-1 mb-2 font-mono text-[9.5px] shrink-0">
        {(['ALL', 'OPEN', 'ESCALATED', 'ACKNOWLEDGED'] as const).map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setFilter(tab)}
            className={`py-1 rounded border cursor-pointer transition-colors text-center ${
              filter === tab
                ? 'border-cyan-400/60 bg-cyan-500/15 text-cyan-200 font-semibold'
                : 'border-white/[0.06] bg-[#050912]/80 text-slate-400 hover:text-slate-100'
            }`}
          >
            {tab === 'ACKNOWLEDGED' ? 'ACKED' : tab}
          </button>
        ))}
      </div>

      {/* Pending Live Stream Banner when queue locked on hover */}
      {bufferedCount > 0 && (
        <button
          type="button"
          onClick={() => {
            setManualPaused(false);
            setFrozenSnapshot(alerts);
          }}
          className="mb-2 py-1 px-2.5 rounded-md bg-cyan-500/15 border border-cyan-400/40 text-cyan-200 font-mono text-[10px] flex items-center justify-between cursor-pointer shrink-0 hover:bg-cyan-500/25"
        >
          <span>+{bufferedCount} NEW TELEMETRY ALERTS</span>
          <span className="underline">SYNC</span>
        </button>
      )}

      {/* Sleek Internal Scrolling List without layout-thrashing animations */}
      <div className="flex-1 min-h-0 overflow-y-auto hud-scroll space-y-2 pr-1">
        {visible.length === 0 ? (
          <div className="border border-dashed border-white/10 rounded-lg p-6 text-center font-mono text-[11px] text-slate-500">
            No events matching filter. Monitoring live Kafka/SSE feed...
          </div>
        ) : (
          visible.map((alert) => (
            <div
              key={alert.alert_id}
              className={`border border-white/[0.08] border-l-[3px] rounded-lg p-2.5 transition-colors duration-150 ${
                SEV_ACCENT[alert.severity] ?? SEV_ACCENT.INFO
              }`}
            >
              <div className="flex items-center justify-between gap-2 font-mono text-[10px] mb-1">
                <span className="text-white font-semibold truncate">
                  {alert.camera_id} · {alert.severity}
                </span>
                <span
                  className={`px-1.5 py-0.5 text-[9px] rounded border shrink-0 ${
                    STATUS_BADGE[alert.status] ?? STATUS_BADGE.DISMISSED
                  }`}
                >
                  {alert.status}
                </span>
              </div>

              <p className="text-[11px] leading-snug text-slate-200 mb-1.5 line-clamp-2">
                {alert.reason}
              </p>

              <div className="flex items-center justify-between font-mono text-[9.5px] text-slate-500 mb-2">
                <span>{alert.sector}</span>
                <span className="tabular-nums">
                  {new Date(alert.timestamp_utc).toLocaleTimeString()}
                </span>
              </div>

              {alert.status === 'OPEN' && (
                <div className="flex gap-1.5 font-mono text-[10px]">
                  <motion.button
                    whileTap={{ scale: 0.96 }}
                    type="button"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'ACKNOWLEDGED')}
                    className="flex-1 py-1 px-2 rounded bg-emerald-500/15 border border-emerald-400/40 text-emerald-200 hover:bg-emerald-500/25 flex items-center justify-center gap-1 cursor-pointer transition-colors"
                  >
                    <CheckCircle2 className="w-3 h-3" /> ACK
                  </motion.button>
                  <motion.button
                    whileTap={{ scale: 0.96 }}
                    type="button"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'ESCALATED')}
                    className="flex-1 py-1 px-2 rounded bg-rose-500/15 border border-rose-400/40 text-rose-200 hover:bg-rose-500/25 flex items-center justify-center gap-1 cursor-pointer transition-colors"
                  >
                    <AlertTriangle className="w-3 h-3" /> ESCALATE
                  </motion.button>
                  <motion.button
                    whileTap={{ scale: 0.96 }}
                    type="button"
                    title="Dismiss Alert"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'DISMISSED')}
                    className="py-1 px-2 rounded bg-slate-800/60 border border-white/10 text-slate-300 hover:bg-slate-700/70 flex items-center justify-center cursor-pointer transition-colors"
                  >
                    <XCircle className="w-3 h-3" />
                  </motion.button>
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
