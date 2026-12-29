import { useState } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Shield } from 'lucide-react';
import { triageAlert } from '../api/client';
import type { TacticalAlert, TriageStatus } from '../types';

interface AlertTriageFeedProps {
  alerts: TacticalAlert[];
  onAlertUpdated: (updated: TacticalAlert) => void;
}

const SEV_STYLE: Record<string, string> = {
  CRITICAL: 'border-l-rose-500 bg-rose-950/20',
  HIGH: 'border-l-amber-500 bg-amber-950/15',
  MEDIUM: 'border-l-sky-500 bg-sky-950/15',
  INFO: 'border-l-emerald-500 bg-emerald-950/10',
};

export function AlertTriageFeed({ alerts, onAlertUpdated }: AlertTriageFeedProps) {
  const [filter, setFilter] = useState<'ALL' | TriageStatus>('ALL');
  const [busyId, setBusyId] = useState<string | null>(null);

  const visible =
    filter === 'ALL' ? alerts : alerts.filter((a) => a.status === filter);

  async function handleAction(
    alertId: string,
    action: Exclude<TriageStatus, 'OPEN'>,
  ) {
    setBusyId(alertId);
    try {
      const updated = await triageAlert(alertId, action, `Operator ${action.toLowerCase()} via ARGUS HUD`);
      onAlertUpdated(updated);
    } finally {
      setBusyId(null);
    }
  }

  return (
    <aside className="bg-[#0a0f1a] border border-[#1a2233] rounded-lg p-3 flex flex-col h-full min-h-[540px]">
      <div className="flex items-center justify-between mb-3">
        <div className="flex items-center gap-2 font-mono text-xs tracking-widest text-[#9BA3B4] uppercase">
          <Shield className="w-3.5 h-3.5 text-rose-400" />
          <span>// OPERATOR-IN-THE-LOOP TRIAGE</span>
        </div>
        <span className="font-mono text-[10px] text-[#7E8799]">
          {alerts.length} EVENTS
        </span>
      </div>

      <div className="flex gap-1.5 mb-3 font-mono text-[10px]">
        {(['ALL', 'OPEN', 'ESCALATED', 'ACKNOWLEDGED'] as const).map((tab) => (
          <button
            key={tab}
            type="button"
            onClick={() => setFilter(tab)}
            className={`px-2 py-1 rounded border cursor-pointer transition-colors ${
              filter === tab
                ? 'border-cyan-400 bg-cyan-500/15 text-cyan-200'
                : 'border-[#1a2233] bg-[#050912] text-[#7E8799] hover:text-[#F2EFE6]'
            }`}
          >
            {tab}
          </button>
        ))}
      </div>

      <div className="flex-1 overflow-y-auto space-y-2.5 pr-1 max-h-[680px]">
        {visible.length === 0 ? (
          <div className="border border-dashed border-[#1a2233] rounded p-6 text-center font-mono text-xs text-[#6A7385]">
            No alerts matching filter. Monitoring live Kafka/SSE stream...
          </div>
        ) : (
          visible.map((alert) => (
            <div
              key={alert.alert_id}
              className={`border border-[#1a2233] border-l-4 rounded p-2.5 ${
                SEV_STYLE[alert.severity] ?? SEV_STYLE.INFO
              }`}
            >
              <div className="flex items-center justify-between font-mono text-[10px] mb-1">
                <span className="text-[#F2EFE6] font-semibold">
                  {alert.camera_id} · {alert.severity}
                </span>
                <span className="px-1.5 py-0.5 rounded bg-[#050912] border border-[#243047] text-[#9BA3B4]">
                  {alert.status}
                </span>
              </div>
              <p className="text-xs text-[#E4E1D8] mb-1.5">{alert.reason}</p>
              <div className="font-mono text-[10px] text-[#7E8799] mb-2">
                {alert.sector} · {new Date(alert.timestamp_utc).toLocaleTimeString()}
              </div>

              {alert.status === 'OPEN' && (
                <div className="flex gap-1.5 font-mono text-[10px]">
                  <button
                    type="button"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'ACKNOWLEDGED')}
                    className="flex-1 py-1 px-2 rounded bg-emerald-500/15 border border-emerald-500/40 text-emerald-200 hover:bg-emerald-500/25 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <CheckCircle2 className="w-3 h-3" /> ACK
                  </button>
                  <button
                    type="button"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'ESCALATED')}
                    className="flex-1 py-1 px-2 rounded bg-rose-500/15 border border-rose-500/40 text-rose-200 hover:bg-rose-500/25 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <AlertTriangle className="w-3 h-3" /> ESCALATE
                  </button>
                  <button
                    type="button"
                    disabled={busyId === alert.alert_id}
                    onClick={() => handleAction(alert.alert_id, 'DISMISSED')}
                    className="py-1 px-2 rounded bg-slate-700/30 border border-slate-600/40 text-slate-300 hover:bg-slate-700/50 flex items-center justify-center gap-1 cursor-pointer"
                  >
                    <XCircle className="w-3 h-3" />
                  </button>
                </div>
              )}
            </div>
          ))
        )}
      </div>
    </aside>
  );
}
