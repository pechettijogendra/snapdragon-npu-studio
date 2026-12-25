import {
  ArrowRight,
  CheckCircle2,
  Clock3,
  Cpu,
  Gauge,
  Image,
  MemoryStick,
  Play,
  ScanLine,
  Zap,
} from 'lucide-react'
import MetricCard from '../components/MetricCard.jsx'
import PerformanceChart from '../components/PerformanceChart.jsx'

const modelNames = {
  yolo: 'YOLO11n',
  classification: 'MobileNetV2',
}

function Overview({
  benchmark,
  benchmarkLoading,
  currentModel,
  health,
  lastResult,
  mode,
  onNavigate,
  onRunBenchmark,
  processedCount,
  system,
  benchmarkError,
}) {
  const modelKey = currentModel === 'classification' ? 'MobileNetV2' : 'YOLO11n'
  const benchmarkModel = benchmark?.models?.[modelKey]
  const average = benchmarkModel?.[mode]?.average_ms
  const providerName =
    (lastResult?.mode === mode && lastResult.provider) ||
    (mode === 'cpu'
      ? 'CPUExecutionProvider'
      : health?.status === 'ready'
        ? 'QNN · verified'
        : 'Unavailable')
  const memoryUsedPercent = system?.memory_total_mb
    ? Math.round(
        ((system.memory_total_mb - system.memory_available_mb) /
          system.memory_total_mb) *
          100,
      )
    : null
  const qnnVerified =
    health?.status === 'ready' &&
    health?.cpu_fallback_disabled_for_npu === true &&
    health?.yolo?.npu_profile?.QNNExecutionProvider > 0
  const hardwareHealthy = health?.status === 'ready' && qnnVerified

  const quickLinks = [
    { page: 'classification', label: 'Image Classification', icon: Image, tone: 'blue' },
    { page: 'detection', label: 'YOLO Detection', icon: ScanLine, tone: 'red' },
    { page: 'webcam', label: 'Live Webcam', icon: Cpu, tone: 'purple' },
    { page: 'benchmark', label: 'Benchmark Lab', icon: Gauge, tone: 'orange' },
    { page: 'monitor', label: 'NPU Monitor', icon: MemoryStick, tone: 'blue' },
  ]

  return (
    <div className="overview-page">
      <section className="hero-panel">
        <div className="hero-glow hero-glow-a" aria-hidden="true" />
        <div className="hero-glow hero-glow-b" aria-hidden="true" />
        <div className="hero-copy">
          <p className="hero-eyebrow">
            <span className="eyebrow-line" />
            ON-DEVICE AI · LOCAL BY DESIGN
          </p>
          <h2>
            Intelligence <span>at the Edge.</span>
          </h2>
          <p className="hero-description">
            Explore accelerated AI inference on your Qualcomm Snapdragon NPU.
            <br />
            <span>Powered by on-device AI acceleration.</span>
          </p>
          <div className="hero-actions">
            <button
              className="button-primary"
              type="button"
              onClick={() => onNavigate(currentModel === 'classification' ? 'classification' : 'detection')}
            >
              <Play size={15} fill="currentColor" />
              Launch AI Lab
            </button>
            <button
              className="button-secondary"
              type="button"
              disabled={benchmarkLoading}
              onClick={onRunBenchmark}
            >
              <Gauge size={16} />
              {benchmarkLoading ? 'Measuring…' : 'Run Benchmark'}
            </button>
          </div>
        </div>

        <div className="hero-orbit" aria-hidden="true">
          <span className="orbit orbit-one" />
          <span className="orbit orbit-two" />
          <span className="orbit orbit-three" />
          <span className="orbit-core">
            <img src="/brand/snapdragon-logo.png" alt="" />
          </span>
          <span className="orbit-spark spark-one" />
          <span className="orbit-spark spark-two" />
        </div>

        <div className="hero-status-card">
          <span className="hero-status-title">Snapdragon NPU</span>
          <span className={`active-pill ${hardwareHealthy ? 'is-active' : 'is-waiting'}`}>
            <span className="status-dot" />
            {hardwareHealthy ? 'Active' : 'Unavailable'}
          </span>
          <span className="hero-status-caption">
            {qnnVerified ? 'Strict QNN execution verified' : 'QNN status not verified'}
          </span>
          <div className="status-wave" aria-hidden="true">
            <span /><span /><span /><span /><span /><span /><span />
          </div>
        </div>
      </section>

      <section className="metrics-grid" aria-label="Live performance metrics">
        <MetricCard
          label="Active Model"
          value={modelNames[currentModel]}
          hint={currentModel === 'yolo' ? 'Object Detection' : 'Image Classification'}
          icon={Cpu}
          tone="red"
        />
        <MetricCard
          label="Execution Provider"
          value={mode === 'npu' && qnnVerified ? 'QNN (strict)' : providerName}
          hint={mode === 'npu' && qnnVerified ? 'QNN startup profile verified' : 'Current selection'}
          icon={Zap}
          tone="purple"
        />
        <MetricCard
          label="Avg Inference Time"
          value={average !== undefined ? `${average} ms` : 'Unavailable'}
          hint={average !== undefined ? `Measured ${benchmark.settings.runs} runs` : 'Run benchmark to measure'}
          icon={Clock3}
          tone="orange"
        />
        <MetricCard
          label="Processed Images"
          value={processedCount.toLocaleString()}
          hint="This browser session"
          icon={Image}
          tone="green"
        />
        <MetricCard
          label="Current FPS"
          value={lastResult?.fps ? `${lastResult.fps} FPS` : 'Unavailable'}
          hint={lastResult ? 'Last inference measurement' : 'Run inference to measure'}
          icon={Gauge}
          tone="blue"
        />
        <MetricCard
          label="Hardware Status"
          value={health ? (hardwareHealthy ? 'Healthy' : 'Not verified') : 'Checking…'}
          hint={qnnVerified ? 'Strict NPU session ready' : 'No utilization telemetry'}
          icon={CheckCircle2}
          tone="purple"
        />
      </section>

      <div className="overview-panels">
        <PerformanceChart benchmark={benchmark} modelKey={modelKey} />

        <section className="panel hardware-panel">
          <div className="panel-heading">
            <div className="panel-title">
              <span className="panel-icon purple-icon"><Cpu size={15} /></span>
              <h2>Hardware Information</h2>
            </div>
            <span className="panel-context">Live status</span>
          </div>
          <div className="hardware-content">
            <div className={`npu-ring ${qnnVerified ? 'is-ready' : ''}`}>
              <div className="npu-ring-inner">
                <Cpu size={22} />
                <strong>NPU</strong>
                <span>{qnnVerified ? 'Verified' : 'Unavailable'}</span>
              </div>
            </div>
            <div className="hardware-details">
              <div className="hardware-row">
                <span className="hardware-row-icon cpu-row"><Cpu size={13} /></span>
                <span>CPU usage</span>
                <strong>{system ? `${system.cpu_usage_percent}%` : 'Unavailable'}</strong>
                <i className="hardware-track"><i className={system ? 'track-cpu' : 'track-unavailable'} style={{ width: `${system?.cpu_usage_percent ?? 0}%` }} /></i>
              </div>
              <div className="hardware-row">
                <span className="hardware-row-icon npu-row"><Zap size={13} /></span>
                <span>NPU utilization</span>
                <strong title={system?.npu_utilization_note || 'Hardware utilization data unavailable.'}>Unavailable</strong>
                <i className="hardware-track"><i className="track-unavailable" /></i>
              </div>
              <div className="hardware-row">
                <span className="hardware-row-icon memory-row"><MemoryStick size={13} /></span>
                <span>System memory</span>
                <strong>{memoryUsedPercent !== null ? `${memoryUsedPercent}%` : 'Unavailable'}</strong>
                <i className="hardware-track"><i className={memoryUsedPercent !== null ? 'track-memory' : 'track-unavailable'} style={{ width: `${memoryUsedPercent ?? 0}%` }} /></i>
              </div>
              <div className="hardware-meta">
                <span><CheckCircle2 size={12} /> QNN profile: {qnnVerified ? 'verified' : 'unavailable'}</span>
                <span><Cpu size={12} /> Active model: {modelNames[currentModel]}</span>
                <span><MemoryStick size={12} /> Process RSS: {system ? `${system.process_rss_mb} MB` : 'Unavailable'}</span>
              </div>
            </div>
          </div>
        </section>

        <section className="promo-panel">
          <div className="promo-chip-art" aria-hidden="true">
            <span className="chip-glow" />
            <div className="chip-face">
              <Cpu size={31} />
              <span>EDGE AI</span>
            </div>
            <span className="chip-pin pin-a" />
            <span className="chip-pin pin-b" />
          </div>
          <p>AI, right here.</p>
          <span>Fast. Private. On-device.</span>
        </section>
      </div>

      {benchmarkError && <p className="inline-error" role="alert">{benchmarkError}</p>}

      <section className="quick-section">
        <div className="quick-heading">
          <h2><Zap size={16} /> Quick Access</h2>
          <span>Choose an AI workspace</span>
        </div>
        <div className="quick-grid">
          {quickLinks.map(({ page, label, icon: Icon, tone }) => (
            <button
              className={`quick-card tone-${tone}`}
              key={page}
              type="button"
              onClick={() => onNavigate(page)}
            >
              <span className="quick-icon"><Icon size={21} /></span>
              <span>{label}</span>
              <span className="quick-arrow"><ArrowRight size={15} /></span>
            </button>
          ))}
        </div>
      </section>
    </div>
  )
}

export default Overview
