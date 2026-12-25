import { CheckCircle2, Cpu, FileBox, HardDrive, TriangleAlert } from 'lucide-react'

function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return 'Unavailable'
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

function ModelsPage({ models, modelsError, onRefresh }) {
  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">LOCAL MODEL FILES</p>
          <h2>Model Library</h2>
          <p>Only files found in the project model directory are listed.</p>
        </div>
        <button className="button-secondary" type="button" onClick={onRefresh}>
          <HardDrive size={14} /> Refresh inventory
        </button>
      </div>
      {modelsError && <p className="inline-error" role="alert">{modelsError}</p>}
      <div className="model-grid">
        {(models ?? []).map((model) => (
          <article className="panel model-card" key={model.filename}>
            <div className="model-card-head">
              <span className="model-file-icon"><FileBox size={19} /></span>
              <span className={`model-status ${model.loaded ? 'is-loaded' : ''}`}>
                {model.loaded ? <CheckCircle2 size={12} /> : <TriangleAlert size={12} />}
                {model.loaded ? 'Loaded' : 'File detected'}
              </span>
            </div>
            <h3>{model.name}</h3>
            <p>{model.task} · {model.format}</p>
            <div className="model-meta-row"><span>File size</span><strong>{formatBytes(model.size_bytes)}</strong></div>
            <div className="model-meta-row"><span>Input</span><strong>{model.input?.[0]?.shape?.join(' × ') ?? 'Not loaded'}</strong></div>
            <div className="model-meta-row"><span>Output</span><strong>{model.output?.[0]?.shape?.join(' × ') ?? 'Not loaded'}</strong></div>
            <div className="model-meta-row"><span>QNN profile</span><strong>{model.qnn_profile?.QNNExecutionProvider ? 'Verified' : 'Not run'}</strong></div>
            <button className="model-load-button" type="button" disabled title={model.loaded ? 'This model is already loaded by the backend.' : 'Additional model loading is not supported by the current backend.'}>
              <Cpu size={14} /> {model.loaded ? 'Loaded by backend' : 'Loading unavailable'}
            </button>
          </article>
        ))}
        {!models?.length && !modelsError && (
          <div className="panel empty-library">
            <FileBox size={21} />
            <strong>No supported model files found</strong>
            <span>Place ONNX or PyTorch model files in the local models folder.</span>
          </div>
        )}
      </div>
    </div>
  )
}

export default ModelsPage
