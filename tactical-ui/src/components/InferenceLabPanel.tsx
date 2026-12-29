import { useState } from 'react';
import { Gauge, UploadCloud } from 'lucide-react';
import { inferUploadedFrame, runLiveBenchmark } from '../api/client';
import type { BenchmarkReport, CameraSummary, FrameInferenceEvent } from '../types';

interface InferenceLabPanelProps {
  cameras: CameraSummary[];
}

export function InferenceLabPanel({ cameras }: InferenceLabPanelProps) {
  const [selectedCam, setSelectedCam] = useState(cameras[0]?.camera_id ?? 'CAM-DEL-01');
  const [bench, setBench] = useState<BenchmarkReport | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [inferResult, setInferResult] = useState<FrameInferenceEvent | null>(null);
  const [uploading, setUploading] = useState(false);

  async function handleBenchmark() {
    setBenchLoading(true);
    try {
      const report = await runLiveBenchmark(25);
      setBench(report);
    } finally {
      setBenchLoading(false);
    }
  }

  async function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    try {
      const evt = await inferUploadedFrame(selectedCam, file);
      setInferResult(evt);
    } finally {
      setUploading(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
      <section className="bg-[#0a0f1a] border border-[#1a2233] rounded-lg p-5">
        <div className="flex items-center justify-between mb-4">
          <div className="flex items-center gap-2 font-mono text-xs tracking-widest text-[#9BA3B4] uppercase">
            <Gauge className="w-4 h-4 text-cyan-400" />
            <span>// LIVE CV INFERENCE ENGINE BENCHMARK</span>
          </div>
          <button
            type="button"
            onClick={handleBenchmark}
            disabled={benchLoading}
            className="px-3 py-1.5 bg-[#F2EFE6] text-[#050912] font-mono text-xs font-semibold rounded hover:bg-[#D5D6D8] cursor-pointer"
          >
            {benchLoading ? 'RUNNING 25 FRAMES...' : 'RUN LATENCY BENCHMARK'}
          </button>
        </div>

        <p className="text-xs text-[#9BA3B4] mb-4">
          Measures end-to-end preprocessing (CLAHE + letterbox), object detection, ResNet ROI classification, Kalman-IoU tracking, and homography projection latency on live frames.
        </p>

        {bench && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
            <div className="p-3 bg-[#050912] border border-[#1a2233] rounded">
              <div className="text-[10px] text-[#7E8799]">P50 LATENCY</div>
              <div className="text-lg font-semibold text-cyan-300">{bench.p50_ms} ms</div>
            </div>
            <div className="p-3 bg-[#050912] border border-[#1a2233] rounded">
              <div className="text-[10px] text-[#7E8799]">P95 LATENCY</div>
              <div className="text-lg font-semibold text-amber-300">{bench.p95_ms} ms</div>
            </div>
            <div className="p-3 bg-[#050912] border border-[#1a2233] rounded">
              <div className="text-[10px] text-[#7E8799]">MEAN</div>
              <div className="text-lg font-semibold text-[#F2EFE6]">{bench.mean_ms} ms</div>
            </div>
            <div className="p-3 bg-[#050912] border border-[#1a2233] rounded">
              <div className="text-[10px] text-[#7E8799]">THROUGHPUT</div>
              <div className="text-lg font-semibold text-emerald-300">{bench.throughput_fps} FPS</div>
            </div>
          </div>
        )}
      </section>

      <section className="bg-[#0a0f1a] border border-[#1a2233] rounded-lg p-5">
        <div className="flex items-center gap-2 font-mono text-xs tracking-widest text-[#9BA3B4] uppercase mb-4">
          <UploadCloud className="w-4 h-4 text-emerald-400" />
          <span>// SINGLE-FRAME CV UPLOAD DIAGNOSTICS</span>
        </div>

        <div className="flex flex-wrap items-center gap-3 mb-4">
          <select
            value={selectedCam}
            onChange={(e) => setSelectedCam(e.target.value)}
            className="bg-[#050912] border border-[#1a2233] rounded px-3 py-1.5 font-mono text-xs text-[#F2EFE6]"
          >
            {cameras.map((c) => (
              <option key={c.camera_id} value={c.camera_id}>
                {c.camera_id} — {c.name}
              </option>
            ))}
          </select>

          <label className="px-3 py-1.5 bg-cyan-500/15 border border-cyan-400/50 text-cyan-200 font-mono text-xs rounded cursor-pointer hover:bg-cyan-500/25">
            {uploading ? 'PROCESSING...' : 'UPLOAD IMAGE TO /api/v1/infer'}
            <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
          </label>
        </div>

        {inferResult && (
          <pre className="p-3 bg-[#050912] border border-[#1a2233] rounded font-mono text-[11px] text-emerald-200 overflow-x-auto max-h-64">
            {JSON.stringify(inferResult, null, 2)}
          </pre>
        )}
      </section>
    </div>
  );
}
