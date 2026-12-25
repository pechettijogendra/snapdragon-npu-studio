import { useEffect, useRef, useState } from 'react'
import {
  CheckCircle2,
  Download,
  Eye,
  EyeOff,
  FileImage,
  ImagePlus,
  LoaderCircle,
  Play,
  RotateCcw,
  ScanLine,
  SlidersHorizontal,
  Upload,
} from 'lucide-react'

const MAX_FILE_BYTES = 20 * 1024 * 1024

function InferencePage({ task, mode, onResult }) {
  const isDetection = task === 'detection'
  const [file, setFile] = useState(null)
  const [previewUrl, setPreviewUrl] = useState('')
  const [result, setResult] = useState(null)
  const [confidence, setConfidence] = useState(0.25)
  const [showBoxes, setShowBoxes] = useState(true)
  const [showLabels, setShowLabels] = useState(true)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const fileInputRef = useRef(null)
  const canvasRef = useRef(null)
  const previewUrlRef = useRef('')

  useEffect(() => () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
  }, [])

  useEffect(() => {
    if (!isDetection || !previewUrl || !canvasRef.current) return undefined

    let active = true
    const image = new window.Image()
    image.onload = () => {
      if (!active || !canvasRef.current) return
      const canvas = canvasRef.current
      const context = canvas.getContext('2d')
      if (!context) return
      canvas.width = image.naturalWidth
      canvas.height = image.naturalHeight
      context.drawImage(image, 0, 0)

      if (!result || !showBoxes) return
      const lineWidth = Math.max(2, canvas.width / 400)
      context.lineWidth = lineWidth
      context.font = `600 ${Math.max(13, canvas.width / 60)}px Segoe UI`
      for (const detection of result.detections ?? []) {
        const [x1, y1, x2, y2] = detection.box
        context.strokeStyle = '#ff344c'
        context.shadowColor = '#e31837'
        context.shadowBlur = 8
        context.strokeRect(x1, y1, x2 - x1, y2 - y1)
        context.shadowBlur = 0
        if (showLabels) {
          const label = `${detection.label} ${(detection.confidence * 100).toFixed(1)}%`
          const labelY = Math.max(0, y1 - 25)
          const width = context.measureText(label).width + 12
          context.fillStyle = '#e31837'
          context.fillRect(x1, labelY, width, 25)
          context.fillStyle = '#ffffff'
          context.fillText(label, x1 + 6, Math.max(17, labelY + 18))
        }
      }
    }
    image.src = previewUrl

    return () => {
      active = false
      image.onload = null
    }
  }, [isDetection, previewUrl, result, showBoxes, showLabels])

  const acceptFile = (candidate) => {
    if (!candidate) return
    if (!candidate.type.startsWith('image/')) {
      setError('Choose a supported image file.')
      return
    }
    if (candidate.size > MAX_FILE_BYTES) {
      setError('Image exceeds the 20 MB upload limit.')
      return
    }
    setError('')
    setResult(null)
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = URL.createObjectURL(candidate)
    setPreviewUrl(previewUrlRef.current)
    setFile(candidate)
  }

  const runInference = async () => {
    if (!file) {
      setError('Choose an image before running inference.')
      return
    }

    setLoading(true)
    setError('')
    try {
      const form = new FormData()
      form.append('file', file)
      const endpoint = isDetection ? 'detect' : 'classify'
      const confidenceParam = isDetection
        ? `&confidence_threshold=${confidence}`
        : ''
      const response = await fetch(
        `/api/${endpoint}?mode=${mode}${confidenceParam}`,
        { method: 'POST', body: form },
      )
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Inference request failed.')
      }
      setResult(data)
      onResult(data)
    } catch (requestError) {
      setError(requestError.message || 'Inference request failed.')
    } finally {
      setLoading(false)
    }
  }

  const clearImage = () => {
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current)
    previewUrlRef.current = ''
    setPreviewUrl('')
    setFile(null)
    setResult(null)
    setError('')
    if (fileInputRef.current) fileInputRef.current.value = ''
  }

  const downloadResult = () => {
    const canvas = canvasRef.current
    if (!canvas || !result) return
    const anchor = document.createElement('a')
    anchor.href = canvas.toDataURL('image/png')
    anchor.download = 'snapdragon-npu-detection.png'
    anchor.click()
  }

  const onDrop = (event) => {
    event.preventDefault()
    acceptFile(event.dataTransfer.files[0])
  }

  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">{isDetection ? 'OBJECT DETECTION' : 'IMAGE CLASSIFICATION'}</p>
          <h2>{isDetection ? 'YOLO Object Detection' : 'Image Classification'}</h2>
          <p>
            {isDetection
              ? 'Run the loaded YOLO11n model and inspect its actual detections.'
              : 'Classify an image with the loaded MobileNetV2 model.'}
          </p>
        </div>
        <span className={`execution-chip ${mode === 'npu' ? 'is-npu' : ''}`}>
          <CheckCircle2 size={14} />
          {mode === 'npu' ? 'Strict QNN NPU' : 'CPUExecutionProvider'}
        </span>
      </div>

      <div className="inference-columns">
        <section className="panel inference-panel">
          <div className="section-title-row">
            <h3><ImagePlus size={16} /> Input image</h3>
            {file && <span className="file-meta">{file.name}</span>}
          </div>
          <div
            className={`image-dropzone ${previewUrl ? 'has-image' : ''}`}
            onDragOver={(event) => event.preventDefault()}
            onDrop={onDrop}
          >
            {previewUrl ? (
              isDetection ? (
                <canvas ref={canvasRef} className="detection-canvas" />
              ) : (
                <img className="classification-preview" src={previewUrl} alt="Selected image preview" />
              )
            ) : (
              <div className="drop-empty">
                <span><Upload size={23} /></span>
                <strong>Drop an image here</strong>
                <small>or browse from your device · max 20 MB</small>
              </div>
            )}
          </div>
          <input
            ref={fileInputRef}
            className="hidden-file-input"
            type="file"
            accept="image/*"
            onChange={(event) => acceptFile(event.target.files?.[0])}
            aria-label="Choose image"
          />
          <div className="inference-controls">
            <button className="button-secondary" type="button" onClick={() => fileInputRef.current?.click()}>
              <FileImage size={15} /> Browse image
            </button>
            <button className="button-primary" type="button" onClick={runInference} disabled={loading}>
              {loading ? <LoaderCircle className="spin-icon" size={15} /> : <Play size={14} fill="currentColor" />}
              {loading ? 'Running…' : isDetection ? 'Run detection' : 'Run classification'}
            </button>
            <button className="button-quiet" type="button" onClick={clearImage} disabled={!file && !result}>
              <RotateCcw size={14} /> Clear
            </button>
            {isDetection && result && (
              <button className="button-quiet" type="button" onClick={downloadResult}>
                <Download size={14} /> Download
              </button>
            )}
          </div>

          {isDetection && (
            <div className="detection-options">
              <label className="threshold-control">
                <span><SlidersHorizontal size={13} /> Confidence threshold</span>
                <strong>{Math.round(confidence * 100)}%</strong>
                <input
                  type="range"
                  min="0.05"
                  max="0.95"
                  step="0.05"
                  value={confidence}
                  onChange={(event) => setConfidence(Number(event.target.value))}
                />
              </label>
              <button
                className={`toggle-chip ${showBoxes ? 'is-on' : ''}`}
                type="button"
                onClick={() => setShowBoxes((visible) => !visible)}
              >
                {showBoxes ? <Eye size={13} /> : <EyeOff size={13} />} Boxes
              </button>
              <button
                className={`toggle-chip ${showLabels ? 'is-on' : ''}`}
                type="button"
                onClick={() => setShowLabels((visible) => !visible)}
              >
                {showLabels ? <Eye size={13} /> : <EyeOff size={13} />} Labels
              </button>
            </div>
          )}
          {error && <p className="inline-error" role="alert">{error}</p>}
        </section>

        <aside className="inference-results-column">
          <section className="panel result-panel">
            <div className="section-title-row">
              <h3>{isDetection ? <ScanLine size={16} /> : <CheckCircle2 size={16} />} Results</h3>
              <span className="panel-context">{result ? result.provider : 'Awaiting inference'}</span>
            </div>
            {result ? (
              <>
                <div className="result-stat-grid">
                  <div><span>Inference</span><strong>{result.inference_ms} ms</strong></div>
                  <div><span>{isDetection ? 'Objects' : 'Predictions'}</span><strong>{isDetection ? (result.detections?.length ?? 0) : (result.predictions?.length ?? 0)}</strong></div>
                </div>
                <div className="prediction-list">
                  {isDetection
                    ? (result.detections ?? []).map((detection, index) => (
                      <div className="prediction-row" key={`${detection.class_id}-${index}`}>
                        <span className="prediction-rank">{String(index + 1).padStart(2, '0')}</span>
                        <span className="prediction-name">{detection.label}</span>
                        <strong>{(detection.confidence * 100).toFixed(1)}%</strong>
                      </div>
                    ))
                    : (result.predictions ?? []).map((prediction, index) => (
                      <div className="prediction-row" key={prediction.label}>
                        <span className="prediction-rank">{String(index + 1).padStart(2, '0')}</span>
                        <span className="prediction-name">{prediction.label}</span>
                        <strong>{prediction.confidence}%</strong>
                      </div>
                    ))}
                  {isDetection && (result.detections?.length ?? 0) === 0 && (
                    <p className="empty-note">No objects exceeded the selected confidence threshold.</p>
                  )}
                </div>
              </>
            ) : (
              <div className="result-empty">
                <span><ScanLine size={19} /></span>
                <strong>Results will appear here</strong>
                <p>Choose an image and run the model to see actual output.</p>
              </div>
            )}
          </section>
          <section className="panel provider-panel">
            <h3><CheckCircle2 size={15} /> Execution details</h3>
            <div className="provider-detail">
              <span>Selected runtime</span>
              <strong>{mode === 'npu' ? 'QNNExecutionProvider' : 'CPUExecutionProvider'}</strong>
            </div>
            <div className="provider-detail">
              <span>CPU fallback</span>
              <strong>{mode === 'npu' ? 'Disabled' : 'Selected CPU mode'}</strong>
            </div>
            <p>Image processing runs locally through the existing FastAPI service.</p>
          </section>
        </aside>
      </div>
    </div>
  )
}

export default InferencePage
