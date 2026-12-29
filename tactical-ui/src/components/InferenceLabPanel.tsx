import { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { Cpu, Database, Gauge, Layers, UploadCloud } from 'lucide-react';
import { fetchModelSummary, inferUploadedFrame, runLiveBenchmark } from '../api/client';
import type {
  BenchmarkReport,
  CameraSummary,
  FrameInferenceEvent,
  ModelArtifactsSummary,
} from '../types';

interface InferenceLabPanelProps {
  cameras: CameraSummary[];
}

export function InferenceLabPanel({ cameras }: InferenceLabPanelProps) {
  const [selectedCam, setSelectedCam] = useState(cameras[0]?.camera_id ?? 'CAM-DEL-01');
  const [bench, setBench] = useState<BenchmarkReport | null>(null);
  const [benchLoading, setBenchLoading] = useState(false);
  const [inferResult, setInferResult] = useState<FrameInferenceEvent | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [summary, setSummary] = useState<ModelArtifactsSummary | null>(null);

  useEffect(() => {
    void fetchModelSummary().then((res) => res && setSummary(res));
  }, []);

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
    setPreviewUrl(URL.createObjectURL(file));
    setUploading(true);
    try {
      const evt = await inferUploadedFrame(selectedCam, file);
      setInferResult(evt);
    } finally {
      setUploading(false);
    }
  }

  const fp32 = summary?.quantization_benchmark?.fp32;
  const int8 = summary?.quantization_benchmark?.int8;
  const clf = summary?.classifier_metrics;
  const curation = summary?.curation_report;

  return (
    <div className="space-y-4 pb-6">
      {/* Row 1: Real Kaggle + VisDrone Training & Quantization Artifacts */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        <section className="hud-glass rounded-xl p-4">
          <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.15em] text-slate-300 uppercase mb-3">
            <Database className="w-4 h-4 text-cyan-400" />
            <span>KAGGLE + VISDRONE DATA AUDIT</span>
          </div>
          {curation ? (
            <div className="space-y-2.5 font-mono text-xs">
              <div className="grid grid-cols-3 gap-2">
                {Object.entries(curation.parsed_images ?? {}).map(([k, v]) => (
                  <div key={k} className="p-2 rounded bg-[#050912] border border-white/[0.06]">
                    <div className="text-[9px] text-slate-500 uppercase truncate">{k}</div>
                    <div className="text-sm font-bold text-white tabular-nums">{v}</div>
                  </div>
                ))}
              </div>
              <div className="p-2.5 rounded bg-[#050912] border border-white/[0.06] text-[10.5px] text-slate-400 space-y-1">
                <div className="flex justify-between">
                  <span>CURATED YOLO SPLIT</span>
                  <span className="text-cyan-300">
                    {curation.curated_splits?.yolo_images?.train ?? 0} train /{' '}
                    {curation.curated_splits?.yolo_images?.val ?? 0} val
                  </span>
                </div>
                <div className="flex justify-between">
                  <span>RESNET-18 ROI CHIPS</span>
                  <span className="text-emerald-300">
                    {curation.curated_splits?.chip_splits?.train ?? 0} train /{' '}
                    {curation.curated_splits?.chip_splits?.val ?? 0} val
                  </span>
                </div>
              </div>
            </div>
          ) : (
            <p className="text-xs font-mono text-slate-500">
              Run download_kaggle_datasets.py to populate curation metrics.
            </p>
          )}
        </section>

        <section className="hud-glass rounded-xl p-4">
          <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.15em] text-slate-300 uppercase mb-3">
            <Cpu className="w-4 h-4 text-emerald-400" />
            <span>FP32 VS INT8 ONNX QUANTIZATION</span>
          </div>
          {fp32 && int8 ? (
            <div className="space-y-3 font-mono text-xs">
              <div>
                <div className="flex justify-between text-[10px] mb-1">
                  <span className="text-slate-400">MODEL FOOTPRINT ({((1 - int8.size_kb / fp32.size_kb) * 100).toFixed(1)}% SMALLER)</span>
                </div>
                <div className="space-y-1.5">
                  <div>
                    <div className="flex justify-between text-[10px] text-slate-300 mb-0.5">
                      <span>FP32 ONNX</span>
                      <span>{(fp32.size_kb / 1024).toFixed(1)} MB · {fp32.fps} FPS</span>
                    </div>
                    <div className="h-2 rounded bg-slate-800 overflow-hidden">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: '100%' }}
                        className="h-full bg-cyan-400"
                      />
                    </div>
                  </div>
                  <div>
                    <div className="flex justify-between text-[10px] text-emerald-300 mb-0.5">
                      <span>QUINT8 INT8 ONNX</span>
                      <span>{(int8.size_kb / 1024).toFixed(1)} MB · {int8.fps} FPS</span>
                    </div>
                    <div className="h-2 rounded bg-slate-800 overflow-hidden">
                      <motion.div
                        initial={{ width: 0 }}
                        animate={{ width: `${Math.round((int8.size_kb / fp32.size_kb) * 100)}%` }}
                        className="h-full bg-emerald-400"
                      />
                    </div>
                  </div>
                </div>
              </div>
              <div className="text-[10px] text-slate-400 flex justify-between border-t border-white/[0.06] pt-2">
                <span>LOGIT PARITY MAE</span>
                <span className="text-cyan-300 font-semibold">{int8.logit_mae_vs_fp32}</span>
              </div>
            </div>
          ) : (
            <p className="text-xs font-mono text-slate-500">Quantization benchmark file not generated yet.</p>
          )}
        </section>

        <section className="hud-glass rounded-xl p-4">
          <div className="flex items-center gap-2 font-mono text-[11px] tracking-[0.15em] text-slate-300 uppercase mb-3">
            <Layers className="w-4 h-4 text-amber-400" />
            <span>TRAINED PIPELINE ARTIFACTS</span>
          </div>
          <div className="space-y-2 font-mono text-[11px]">
            <div className="p-2 rounded bg-[#050912] border border-white/[0.06] flex justify-between">
              <span className="text-slate-400">STAGE-1 DETECTOR (YOLOv8n)</span>
              <span className={summary?.detector_exists ? 'text-emerald-300' : 'text-amber-300'}>
                {summary?.detector_exists ? 'ONNX READY' : 'FALLBACK'}
              </span>
            </div>
            <div className="p-2 rounded bg-[#050912] border border-white/[0.06] flex justify-between">
              <span className="text-slate-400">STAGE-2 CLASSIFIER ({clf?.arch ?? 'resnet18'})</span>
              <span className="text-cyan-300">
                {clf ? `${(clf.best_val_acc * 100).toFixed(1)}% VAL ACC` : 'READY'}
              </span>
            </div>
            <div className="flex flex-wrap gap-1 pt-1">
              {(summary?.detector_classes ?? clf?.classes ?? []).map((cls) => (
                <span
                  key={cls}
                  className="px-2 py-0.5 text-[9.5px] rounded bg-cyan-500/10 border border-cyan-400/30 text-cyan-200"
                >
                  {cls}
                </span>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Row 2: Live Benchmark & Image Upload Diagnostics */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <section className="hud-glass rounded-xl p-5">
          <div className="flex items-center justify-between mb-3">
            <div className="flex items-center gap-2 font-mono text-xs tracking-[0.15em] text-slate-300 uppercase">
              <Gauge className="w-4 h-4 text-cyan-400" />
              <span>LIVE CV INFERENCE ENGINE BENCHMARK</span>
            </div>
            <motion.button
              whileTap={{ scale: 0.96 }}
              type="button"
              onClick={handleBenchmark}
              disabled={benchLoading}
              className="px-3.5 py-1.5 bg-gradient-to-r from-cyan-300 to-sky-200 text-[#04070f] font-mono text-xs font-bold rounded-md hover:brightness-105 cursor-pointer shadow-[0_0_16px_rgba(34,211,238,0.28)]"
            >
              {benchLoading ? 'RUNNING 25 FRAMES...' : 'RUN LATENCY BENCHMARK'}
            </motion.button>
          </div>

          <p className="text-xs text-slate-400 mb-4 leading-relaxed">
            Benchmarks live CLAHE preprocessing, Stage-1 YOLOv8n detection, batched ResNet-18 ONNX classification, Kalman-IoU tracking, and homography geo-projection.
          </p>

          {bench && (
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 font-mono">
              <div className="p-3 bg-[#040812] border border-white/[0.07] rounded-lg">
                <div className="text-[10px] text-slate-500">P50 LATENCY</div>
                <div className="text-lg font-bold text-cyan-300">{bench.p50_ms} ms</div>
              </div>
              <div className="p-3 bg-[#040812] border border-white/[0.07] rounded-lg">
                <div className="text-[10px] text-slate-500">P95 LATENCY</div>
                <div className="text-lg font-bold text-amber-300">{bench.p95_ms} ms</div>
              </div>
              <div className="p-3 bg-[#040812] border border-white/[0.07] rounded-lg">
                <div className="text-[10px] text-slate-500">MEAN</div>
                <div className="text-lg font-bold text-white">{bench.mean_ms} ms</div>
              </div>
              <div className="p-3 bg-[#040812] border border-white/[0.07] rounded-lg">
                <div className="text-[10px] text-slate-500">THROUGHPUT</div>
                <div className="text-lg font-bold text-emerald-300">{bench.throughput_fps} FPS</div>
              </div>
            </div>
          )}
        </section>

        <section className="hud-glass rounded-xl p-5">
          <div className="flex items-center gap-2 font-mono text-xs tracking-[0.15em] text-slate-300 uppercase mb-3">
            <UploadCloud className="w-4 h-4 text-emerald-400" />
            <span>SINGLE-FRAME CV UPLOAD DIAGNOSTICS</span>
          </div>

          <div className="flex flex-wrap items-center gap-3 mb-4">
            <select
              value={selectedCam}
              onChange={(e) => setSelectedCam(e.target.value)}
              className="bg-[#040812] border border-white/10 rounded-md px-3 py-1.5 font-mono text-xs text-slate-200"
            >
              {cameras.map((c) => (
                <option key={c.camera_id} value={c.camera_id}>
                  {c.camera_id} — {c.name}
                </option>
              ))}
            </select>

            <label className="px-3.5 py-1.5 bg-cyan-500/15 border border-cyan-400/50 text-cyan-200 font-mono text-xs rounded-md cursor-pointer hover:bg-cyan-500/25 transition-colors">
              {uploading ? 'PROCESSING...' : 'UPLOAD IMAGE TO /api/v1/infer'}
              <input type="file" accept="image/*" onChange={handleFileChange} className="hidden" />
            </label>
          </div>

          {inferResult && (
            <div className="space-y-3">
              <div className="grid grid-cols-3 gap-2 font-mono text-[10px]">
                <div className="p-2 rounded bg-[#040812] border border-white/[0.06]">
                  <span className="text-slate-500">DETECT</span>{' '}
                  <strong className="text-cyan-300">{inferResult.detect_ms} ms</strong>
                </div>
                <div className="p-2 rounded bg-[#040812] border border-white/[0.06]">
                  <span className="text-slate-500">CLASSIFY</span>{' '}
                  <strong className="text-emerald-300">{inferResult.classify_ms} ms</strong>
                </div>
                <div className="p-2 rounded bg-[#040812] border border-white/[0.06]">
                  <span className="text-slate-500">TRACK + GEO</span>{' '}
                  <strong className="text-amber-300">{inferResult.track_ms} ms</strong>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                {previewUrl && (
                  <img
                    src={previewUrl}
                    alt="Uploaded probe"
                    className="rounded-lg border border-white/10 max-h-44 w-full object-cover"
                  />
                )}
                <pre className="p-2.5 bg-[#040812] border border-white/10 rounded-lg font-mono text-[10px] text-emerald-200 overflow-auto hud-scroll max-h-44">
                  {JSON.stringify(inferResult, null, 2)}
                </pre>
              </div>
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
