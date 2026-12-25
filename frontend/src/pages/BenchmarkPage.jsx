import { useState } from 'react'
import { Activity, Clock3, Gauge, Play, RotateCw, Zap } from 'lucide-react'
import PerformanceChart from '../components/PerformanceChart.jsx'
import SelectMenu from '../components/SelectMenu.jsx'

function BenchmarkPage({ benchmark, benchmarkError, loading, onRun }) {
  const [modelKey, setModelKey] = useState('YOLO11n')
  const model = benchmark?.models?.[modelKey]
  const speedup =
    model?.npu?.average_ms > 0
      ? (model.cpu.average_ms / model.npu.average_ms).toFixed(1)
      : null

  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">MEASURED PERFORMANCE</p>
          <h2>Benchmark Lab</h2>
          <p>Compare CPU and strict QNN NPU runs using repeated local measurements.</p>
        </div>
        <button className="button-primary" type="button" disabled={loading} onClick={onRun}>
          {loading ? <RotateCw className="spin-icon" size={15} /> : <Play size={14} fill="currentColor" />}
          {loading ? 'Benchmarking…' : 'Run benchmark'}
        </button>
      </div>
      <div className="benchmark-toolbar">
        <SelectMenu
          ariaLabel="Benchmark model"
          className="benchmark-model-select"
          value={modelKey}
          options={[
            { value: 'YOLO11n', label: 'YOLO11n', description: 'Object detection' },
            { value: 'MobileNetV2', label: 'MobileNetV2', description: 'Image classification' },
          ]}
          onChange={setModelKey}
        />
        <span><Activity size={13} /> Values populate from the backend after a real run.</span>
      </div>
      {benchmarkError && <p className="inline-error" role="alert">{benchmarkError}</p>}
      {model && (
        <div className="benchmark-summary">
          <div className="benchmark-stat"><Clock3 size={17} /><span>CPU average<strong>{model.cpu.average_ms} ms</strong></span></div>
          <div className="benchmark-stat"><Zap size={17} /><span>QNN NPU average<strong>{model.npu.average_ms} ms</strong></span></div>
          <div className="benchmark-stat"><Gauge size={17} /><span>Measured speedup<strong>{speedup ? `${speedup}×` : 'Unavailable'}</strong></span></div>
        </div>
      )}
      <div className="benchmark-layout">
        <PerformanceChart benchmark={benchmark} modelKey={modelKey} />
        <section className="panel benchmark-detail-panel">
          <div className="section-title-row"><h3>Run details</h3></div>
          {model ? (
            <div className="benchmark-table-wrap">
              <table className="data-table">
                <thead><tr><th>Metric</th><th>CPU</th><th>QNN NPU</th></tr></thead>
                <tbody>
                  <tr><td>Average</td><td>{model.cpu.average_ms} ms</td><td>{model.npu.average_ms} ms</td></tr>
                  <tr><td>Minimum</td><td>{model.cpu.min_ms} ms</td><td>{model.npu.min_ms} ms</td></tr>
                  <tr><td>Maximum</td><td>{model.cpu.max_ms} ms</td><td>{model.npu.max_ms} ms</td></tr>
                  <tr><td>FPS</td><td>{model.cpu.fps}</td><td>{model.npu.fps}</td></tr>
                  <tr><td>Session load</td><td>{model.cpu_load_ms} ms</td><td>{model.npu_load_ms} ms</td></tr>
                </tbody>
              </table>
              <p className="table-note">{benchmark.settings.warmups} warm-ups · {benchmark.settings.runs} measured runs. {benchmark.settings.memory_note}</p>
            </div>
          ) : (
            <div className="result-empty">
              <span><Gauge size={19} /></span>
              <strong>No benchmark data yet</strong>
              <p>Run a benchmark to show measured averages, ranges, and FPS.</p>
            </div>
          )}
        </section>
      </div>
    </div>
  )
}

export default BenchmarkPage
