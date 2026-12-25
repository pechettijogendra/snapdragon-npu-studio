import { useEffect, useRef, useState } from 'react'
import {
  Camera,
  CircleStop,
  Download,
  LoaderCircle,
  Play,
  ScanLine,
  Trash2,
} from 'lucide-react'

function WebcamPage({ mode, onResult }) {
  const [cameraOn, setCameraOn] = useState(false)
  const [status, setStatus] = useState('Camera is stopped. Start it to capture a picture.')
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)
  const [fps, setFps] = useState(null)
  const [busy, setBusy] = useState(false)
  const [captureReady, setCaptureReady] = useState(false)
  const videoRef = useRef(null)
  const overlayRef = useRef(null)
  const streamRef = useRef(null)
  const latestFrameRef = useRef(null)
  const latestDetectionsRef = useRef([])
  const capturedFrameRef = useRef(null)
  const capturedDetectionsRef = useRef([])
  const captureRequestedRef = useRef(false)
  const runningRef = useRef(false)
  const inFlightRef = useRef(false)
  const timerRef = useRef(0)
  const frameTimesRef = useRef([])

  const drawDetectionMarks = (context, detections, width) => {
    context.lineWidth = Math.max(2, width / 400)
    context.font = `600 ${Math.max(13, width / 60)}px Segoe UI`
    for (const detection of detections ?? []) {
      const [x1, y1, x2, y2] = detection.box
      context.strokeStyle = '#ff344c'
      context.shadowColor = '#e31837'
      context.shadowBlur = 8
      context.strokeRect(x1, y1, x2 - x1, y2 - y1)
      context.shadowBlur = 0
      const label = `${detection.label} ${(detection.confidence * 100).toFixed(1)}%`
      const labelY = Math.max(0, y1 - 25)
      const labelWidth = context.measureText(label).width + 12
      context.fillStyle = '#e31837'
      context.fillRect(x1, labelY, labelWidth, 25)
      context.fillStyle = '#fff'
      context.fillText(label, x1 + 6, Math.max(17, labelY + 18))
    }
  }

  const drawDetections = (detections, width, height) => {
    const canvas = overlayRef.current
    if (!canvas) return
    canvas.width = width
    canvas.height = height
    const context = canvas.getContext('2d')
    if (!context) return
    context.clearRect(0, 0, width, height)
    drawDetectionMarks(context, detections, width)
  }

  const processFrame = async () => {
    const video = videoRef.current
    if (
      !video ||
      video.readyState < 2 ||
      video.videoWidth <= 0 ||
      video.videoHeight <= 0 ||
      inFlightRef.current
    ) return
    const captureThisFrame = captureRequestedRef.current
    captureRequestedRef.current = false
    inFlightRef.current = true
    setBusy(true)
    try {
      const frame = document.createElement('canvas')
      frame.width = video.videoWidth
      frame.height = video.videoHeight
      const context = frame.getContext('2d')
      if (!context) throw new Error('Could not create a camera frame.')
      context.drawImage(video, 0, 0, frame.width, frame.height)
      const blob = await new Promise((resolve) => frame.toBlob(resolve, 'image/jpeg', 0.84))
      if (!blob) throw new Error('Could not encode the camera frame.')

      const form = new FormData()
      form.append('file', blob, 'webcam-frame.jpg')
      const response = await fetch(`/api/detect?mode=${mode}`, {
        method: 'POST',
        body: form,
      })
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Webcam inference failed.')

      setResult(data)
      onResult(data)
      latestFrameRef.current = frame
      latestDetectionsRef.current = data.detections ?? []
      drawDetections(latestDetectionsRef.current, frame.width, frame.height)
      if (captureThisFrame) {
        capturedFrameRef.current = frame
        capturedDetectionsRef.current = latestDetectionsRef.current
        setCaptureReady(true)
        setStatus('Frame captured. Download includes the image and its detections.')
      } else if (!capturedFrameRef.current) {
        setStatus('Live detection is processing frames sequentially.')
      }
      const now = performance.now()
      frameTimesRef.current = [...frameTimesRef.current, now].filter((time) => now - time < 3000)
      if (frameTimesRef.current.length > 1) {
        const times = frameTimesRef.current
        setFps(Number(((times.length - 1) * 1000 / (times.at(-1) - times[0])).toFixed(1)))
      }
      setError('')
    } catch (requestError) {
      if (captureThisFrame) setCaptureReady(false)
      setError(requestError.message || 'Webcam inference failed.')
      setStatus('Frame processing stopped after an error.')
      stopCamera()
    } finally {
      inFlightRef.current = false
      setBusy(false)
    }
  }

  const runLoop = async () => {
    if (!runningRef.current) return
    await processFrame()
    if (runningRef.current) {
      timerRef.current = window.setTimeout(runLoop, 35)
    }
  }

  const startCamera = async () => {
    setError('')
    if (!navigator.mediaDevices?.getUserMedia) {
      setError('Camera access requires localhost or HTTPS in a supported browser.')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: 'environment' } },
        audio: false,
      })
      streamRef.current = stream
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        await videoRef.current.play()
      }
      latestFrameRef.current = null
      latestDetectionsRef.current = []
      capturedFrameRef.current = null
      capturedDetectionsRef.current = []
      captureRequestedRef.current = false
      setCaptureReady(false)
      setResult(null)
      setFps(null)
      const overlay = overlayRef.current
      overlay?.getContext('2d')?.clearRect(0, 0, overlay.width, overlay.height)
      runningRef.current = true
      frameTimesRef.current = []
      setCameraOn(true)
      setStatus('Camera connected. Waiting for the first inference.')
      runLoop()
    } catch (cameraError) {
      setError(`Cannot start camera: ${cameraError.message}`)
      setStatus('Camera is unavailable.')
    }
  }

  function stopCamera() {
    runningRef.current = false
    window.clearTimeout(timerRef.current)
    streamRef.current?.getTracks().forEach((track) => track.stop())
    streamRef.current = null
    if (videoRef.current) videoRef.current.srcObject = null
    setCameraOn(false)
    setStatus('Camera is stopped.')
  }

  const clearDetections = () => {
    setResult(null)
    setFps(null)
    setCaptureReady(false)
    latestFrameRef.current = null
    latestDetectionsRef.current = []
    capturedFrameRef.current = null
    capturedDetectionsRef.current = []
    captureRequestedRef.current = false
    frameTimesRef.current = []
    const canvas = overlayRef.current
    canvas?.getContext('2d')?.clearRect(0, 0, canvas.width, canvas.height)
  }

  const captureFrame = () => {
    if (!runningRef.current) {
      setError('Start the camera before capturing a frame.')
      return
    }
    const video = videoRef.current
    if (!video || video.readyState < 2 || video.videoWidth <= 0 || video.videoHeight <= 0) {
      setError('The camera is still starting. Try capturing again in a moment.')
      return
    }
    captureRequestedRef.current = true
    capturedFrameRef.current = null
    capturedDetectionsRef.current = []
    setCaptureReady(false)
    setError('')
    setStatus(
      inFlightRef.current
        ? 'Capture queued. Waiting for the current frame to finish.'
        : 'Capturing and analyzing this frame.',
    )
    if (!inFlightRef.current) processFrame()
  }

  const downloadFrame = () => {
    const frame = capturedFrameRef.current ?? latestFrameRef.current
    if (!frame?.width || !frame.height) {
      setError('Wait for the camera to process a frame before downloading.')
      return
    }
    const detections = capturedFrameRef.current
      ? capturedDetectionsRef.current
      : latestDetectionsRef.current
    const canvas = document.createElement('canvas')
    canvas.width = frame.width
    canvas.height = frame.height
    const context = canvas.getContext('2d')
    if (!context) {
      setError('Could not prepare the captured image for download.')
      return
    }
    context.drawImage(frame, 0, 0, frame.width, frame.height)
    drawDetectionMarks(context, detections, frame.width)
    const anchor = document.createElement('a')
    anchor.href = canvas.toDataURL('image/png')
    anchor.download = 'snapdragon-npu-webcam-frame.png'
    anchor.click()
  }

  useEffect(() => () => {
    runningRef.current = false
    window.clearTimeout(timerRef.current)
    streamRef.current?.getTracks().forEach((track) => track.stop())
  }, [])

  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">REAL-TIME VISION</p>
          <h2>Live Webcam</h2>
          <p>Start the camera and allow access. Capture a still frame, then download it with its detection boxes.</p>
        </div>
        <span className={`live-badge ${cameraOn ? 'is-live' : ''}`}>
          <span /> {cameraOn ? 'LIVE' : 'STOPPED'}
        </span>
      </div>
      <div className="webcam-layout">
        <section className="panel webcam-panel">
          <div className="webcam-stage">
            <video ref={videoRef} autoPlay muted playsInline />
            <canvas ref={overlayRef} className="webcam-overlay" />
            {!cameraOn && (
              <div className="webcam-empty">
                <Camera size={28} />
                <strong>Camera preview</strong>
                <span>Start the camera and allow browser permission to capture a picture.</span>
              </div>
            )}
            {cameraOn && <span className="live-corner"><i /> LIVE</span>}
          </div>
          <div className="webcam-controls">
            <button className="button-primary" type="button" onClick={startCamera} disabled={cameraOn}>
              <Play size={14} fill="currentColor" /> Start camera
            </button>
            <button className="button-secondary" type="button" onClick={stopCamera} disabled={!cameraOn}>
              <CircleStop size={15} /> Stop camera
            </button>
            <button className="button-secondary" type="button" onClick={captureFrame}>
              {busy ? <LoaderCircle className="spin-icon" size={14} /> : <ScanLine size={14} />}
              {captureReady ? 'Capture again' : 'Capture frame'}
            </button>
            <button className="button-quiet" type="button" onClick={clearDetections}>
              <Trash2 size={14} /> Clear
            </button>
            <button className="button-quiet" type="button" onClick={downloadFrame} disabled={!result}>
              <Download size={14} /> Download
            </button>
          </div>
          <p className="camera-status">{status}</p>
          {error && <p className="inline-error" role="alert">{error}</p>}
        </section>
        <aside className="webcam-side">
          <section className="panel webcam-metrics">
            <h3>Current frame</h3>
            <div className="result-stat-grid">
              <div><span>Live FPS</span><strong>{fps ?? 'Unavailable'}</strong></div>
              <div><span>Inference</span><strong>{result ? `${result.inference_ms} ms` : 'Unavailable'}</strong></div>
              <div><span>Objects</span><strong>{result?.detections?.length ?? '—'}</strong></div>
              <div><span>Provider</span><strong>{result?.provider ?? 'Not run'}</strong></div>
            </div>
          </section>
          <section className="panel result-panel">
            <div className="section-title-row"><h3>Detected objects</h3></div>
            {result?.detections?.length ? (
              <div className="prediction-list">
                {result.detections.map((detection, index) => (
                  <div className="prediction-row" key={`${detection.class_id}-${index}`}>
                    <span className="prediction-rank">{String(index + 1).padStart(2, '0')}</span>
                    <span className="prediction-name">{detection.label}</span>
                    <strong>{(detection.confidence * 100).toFixed(1)}%</strong>
                  </div>
                ))}
              </div>
            ) : (
              <div className="result-empty compact-empty">
                <span><ScanLine size={17} /></span>
                <strong>No detections yet</strong>
                <p>Start the camera to see actual YOLO results.</p>
              </div>
            )}
          </section>
        </aside>
      </div>
    </div>
  )
}

export default WebcamPage
