import { Activity, CheckCircle2, Cpu, MemoryStick, TriangleAlert, Zap } from 'lucide-react'

function MonitorPage({ health, system, systemError }) {
  const verified =
    health?.status === 'ready' &&
    health?.cpu_fallback_disabled_for_npu === true &&
    health?.yolo?.npu_profile?.QNNExecutionProvider > 0

  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">HARDWARE & RUNTIME</p>
          <h2>NPU Monitor</h2>
          <p>Live host metrics and verified provider status from the local service.</p>
        </div>
        <span className={`execution-chip ${verified ? 'is-npu' : ''}`}>
          {verified ? <CheckCircle2 size={14} /> : <TriangleAlert size={14} />}
          {verified ? 'QNN execution verified' : 'QNN verification unavailable'}
        </span>
      </div>
      <div className="monitor-grid">
        <section className="panel monitor-card">
          <span className="monitor-icon green"><Zap size={20} /></span>
          <span className="monitor-label">Qualcomm NPU</span>
          <strong>{verified ? 'Ready' : 'Unavailable'}</strong>
          <p>Strict session profiles: YOLO {health?.yolo?.npu_profile?.QNNExecutionProvider ? 'verified' : 'not verified'} · MobileNet {health?.classification?.npu_profile?.QNNExecutionProvider ? 'verified' : 'not verified'}</p>
        </section>
        <section className="panel monitor-card">
          <span className="monitor-icon purple"><Cpu size={20} /></span>
          <span className="monitor-label">System CPU</span>
          <strong>{system ? `${system.cpu_usage_percent}%` : 'Unavailable'}</strong>
          <p>Host CPU utilization from psutil; not an inference-provider claim.</p>
        </section>
        <section className="panel monitor-card">
          <span className="monitor-icon blue"><MemoryStick size={20} /></span>
          <span className="monitor-label">Process memory</span>
          <strong>{system ? `${system.process_rss_mb} MB` : 'Unavailable'}</strong>
          <p>{system ? `${system.memory_available_mb} MB system memory available` : (systemError || 'Waiting for system telemetry.')}</p>
        </section>
        <section className="panel monitor-card unavailable-monitor">
          <span className="monitor-icon orange"><Activity size={20} /></span>
          <span className="monitor-label">NPU utilization</span>
          <strong>Unavailable</strong>
          <p>{system?.npu_utilization_note || 'Hardware utilization data unavailable.'}</p>
        </section>
      </div>
      <section className="panel provider-status-panel">
        <div className="section-title-row"><h3>Execution proof</h3></div>
        <div className="provider-proof-grid">
          <div><span>QNN provider event · YOLO</span><strong>{health?.yolo?.npu_profile?.QNNExecutionProvider ?? 'Unavailable'}</strong></div>
          <div><span>QNN provider event · MobileNetV2</span><strong>{health?.classification?.npu_profile?.QNNExecutionProvider ?? 'Unavailable'}</strong></div>
          <div><span>CPU fallback for NPU sessions</span><strong>{health?.cpu_fallback_disabled_for_npu ? 'Disabled' : 'Unavailable'}</strong></div>
        </div>
        <p className="table-note">Provider registration alone is not treated as proof; these counts come from startup inference profiles.</p>
      </section>
    </div>
  )
}

export default MonitorPage
