import { useCallback, useEffect, useState } from 'react'
import { Activity, Bell, Settings } from 'lucide-react'
import Sidebar from './components/Sidebar.jsx'
import SelectMenu from './components/SelectMenu.jsx'
import Overview from './pages/Overview.jsx'
import BenchmarkPage from './pages/BenchmarkPage.jsx'
import InferencePage from './pages/InferencePage.jsx'
import ModelsPage from './pages/ModelsPage.jsx'
import MonitorPage from './pages/MonitorPage.jsx'
import SettingsPage from './pages/SettingsPage.jsx'
import WebcamPage from './pages/WebcamPage.jsx'
import './App.css'

const pageTitles = {
  overview: 'Overview',
  classification: 'Image Classification',
  detection: 'YOLO Detection',
  webcam: 'Live Webcam',
  models: 'Model Library',
  benchmark: 'Benchmark Lab',
  monitor: 'NPU Monitor',
  settings: 'Settings',
}

function App() {
  const [page, setPage] = useState('overview')
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false)
  const [health, setHealth] = useState(null)
  const [currentModel, setCurrentModel] = useState('yolo')
  const [mode, setMode] = useState(
    () => window.localStorage.getItem('npu-studio-mode') || 'npu',
  )
  const [lastResult, setLastResult] = useState(null)
  const [processedCount, setProcessedCount] = useState(0)
  const [benchmark, setBenchmark] = useState(null)
  const [benchmarkLoading, setBenchmarkLoading] = useState(false)
  const [benchmarkError, setBenchmarkError] = useState('')
  const [models, setModels] = useState([])
  const [modelsError, setModelsError] = useState('')
  const [system, setSystem] = useState(null)
  const [systemError, setSystemError] = useState('')
  const [notificationOpen, setNotificationOpen] = useState(false)

  useEffect(() => {
    let active = true
    fetch('/api/health')
      .then(async (response) => {
        if (!response.ok) {
          throw new Error(`Health check failed (${response.status})`)
        }
        return response.json()
      })
      .then((data) => {
        if (active) setHealth(data)
      })
      .catch(() => {
        if (active) setHealth({ status: 'unavailable' })
      })

    const refreshModels = async () => {
      try {
        const response = await fetch('/api/models')
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || 'Model inventory failed.')
        if (active) {
          setModels(data.models ?? [])
          setModelsError('')
        }
      } catch (error) {
        if (active) setModelsError(error.message)
      }
    }

    refreshModels()

    const refreshSystem = async () => {
      try {
        const response = await fetch('/api/system')
        const data = await response.json()
        if (!response.ok) throw new Error(data.detail || 'System status failed.')
        if (active) {
          setSystem(data)
          setSystemError('')
        }
      } catch (error) {
        if (active) setSystemError(error.message)
      }
    }

    refreshSystem()
    const systemTimer = window.setInterval(refreshSystem, 10000)

    return () => {
      active = false
      window.clearInterval(systemTimer)
    }
  }, [])

  useEffect(() => {
    window.localStorage.setItem('npu-studio-mode', mode)
  }, [mode])

  useEffect(() => {
    const prefersReducedMotion = window.matchMedia(
      '(prefers-reduced-motion: reduce)',
    ).matches

    if (prefersReducedMotion || typeof window.Lenis !== 'function') {
      return undefined
    }

    const lenis = new window.Lenis({
      duration: 1.05,
      easing: (time) => Math.min(1, 1.001 - 2 ** (-10 * time)),
      smoothWheel: true,
    })
    let frameId = 0

    const animate = (time) => {
      lenis.raf(time)
      frameId = window.requestAnimationFrame(animate)
    }

    frameId = window.requestAnimationFrame(animate)

    return () => {
      window.cancelAnimationFrame(frameId)
      lenis.destroy()
    }
  }, [])

  const runBenchmark = async () => {
    setBenchmarkLoading(true)
    setBenchmarkError('')
    try {
      const response = await fetch('/api/benchmark', { method: 'POST' })
      const data = await response.json()
      if (!response.ok) {
        throw new Error(data.detail || 'Benchmark request failed')
      }
      setBenchmark(data)
    } catch (error) {
      setBenchmarkError(error.message || 'Benchmark request failed.')
    } finally {
      setBenchmarkLoading(false)
    }
  }

  const recordInference = useCallback((result) => {
    setLastResult(result)
    setProcessedCount((count) => count + 1)
  }, [])

  const refreshModels = async () => {
    setModelsError('')
    try {
      const response = await fetch('/api/models')
      const data = await response.json()
      if (!response.ok) throw new Error(data.detail || 'Model inventory failed.')
      setModels(data.models ?? [])
    } catch (error) {
      setModelsError(error.message || 'Could not refresh model inventory.')
    }
  }

  const isQnnVerified =
    health?.status === 'ready' &&
    health?.cpu_fallback_disabled_for_npu === true &&
    health?.yolo?.npu_profile?.QNNExecutionProvider > 0

  return (
    <div className={`app-shell ${sidebarCollapsed ? 'sidebar-collapsed' : ''}`}>
      <Sidebar
        activePage={page}
        collapsed={sidebarCollapsed}
        health={health}
        onNavigate={setPage}
        onToggle={() => setSidebarCollapsed((collapsed) => !collapsed)}
      />

      <div className="app-workspace">
        <header className="topbar">
          <div className="topbar-page">
            <p className="topbar-kicker">SNAPDRAGON NPU STUDIO</p>
            <h1>{pageTitles[page]}</h1>
          </div>

          <div className="topbar-center">
            <SelectMenu
              ariaLabel="Active model"
              className="model-select"
              leadingIcon={<Activity size={17} />}
              value={currentModel}
              options={[
                {
                  value: 'yolo',
                  label: 'Model: YOLO11n',
                  description: 'Object detection',
                },
                {
                  value: 'classification',
                  label: 'Model: MobileNetV2',
                  description: 'Image classification',
                },
              ]}
              onChange={setCurrentModel}
            />

            <div className={`topbar-status ${isQnnVerified ? 'is-good' : ''}`}>
              <span className="status-dot" />
              {health?.status === 'ready' ? 'NPU Connected' : 'Checking NPU'}
            </div>
            <div className={`topbar-status provider-status ${isQnnVerified ? 'is-good' : ''}`}>
              <span className="provider-check">{isQnnVerified ? '✓' : '!'}</span>
              {isQnnVerified ? 'QNNExecutionProvider' : 'NPU not verified'}
            </div>

            <SelectMenu
              ariaLabel="Execution mode"
              className="mode-select"
              compact
              value={mode}
              options={[
                {
                  value: 'npu',
                  label: 'NPU',
                  description: 'QNNExecutionProvider · strict',
                },
                {
                  value: 'cpu',
                  label: 'CPU',
                  description: 'CPUExecutionProvider · baseline',
                },
              ]}
              onChange={setMode}
            />
          </div>

          <div className="topbar-actions">
            <div className="notification-wrap">
              <button
                className="icon-button"
                type="button"
                aria-label="Show system status"
                aria-expanded={notificationOpen}
                onClick={() => setNotificationOpen((open) => !open)}
              >
                <Bell size={17} />
                <span className={`notification-dot ${health ? 'is-live' : ''}`} />
              </button>
              {notificationOpen && (
                <div className="notification-popover glass-panel">
                  <strong>System status</strong>
                  <p>
                    {isQnnVerified
                      ? 'Strict QNN sessions passed startup profiling.'
                      : 'Waiting for a verified QNN health response.'}
                  </p>
                </div>
              )}
            </div>
            <button
              className="avatar-button"
              type="button"
              aria-label="Open settings"
              onClick={() => setPage('settings')}
            >
              <Settings size={16} />
            </button>
          </div>
        </header>

        <main className="page-content">
          {page === 'overview' ? (
            <Overview
              benchmark={benchmark}
              benchmarkLoading={benchmarkLoading}
              currentModel={currentModel}
              health={health}
              lastResult={lastResult}
              mode={mode}
              onNavigate={setPage}
              onRunBenchmark={runBenchmark}
              processedCount={processedCount}
              system={system}
              benchmarkError={benchmarkError}
            />
          ) : page === 'classification' || page === 'detection' ? (
            <InferencePage
              key={page}
              task={page}
              mode={mode}
              onResult={recordInference}
            />
          ) : page === 'webcam' ? (
            <WebcamPage mode={mode} onResult={recordInference} />
          ) : page === 'benchmark' ? (
            <BenchmarkPage
              benchmark={benchmark}
              benchmarkError={benchmarkError}
              loading={benchmarkLoading}
              onRun={runBenchmark}
            />
          ) : page === 'monitor' ? (
            <MonitorPage health={health} system={system} systemError={systemError} />
          ) : page === 'models' ? (
            <ModelsPage models={models} modelsError={modelsError} onRefresh={refreshModels} />
          ) : (
            <SettingsPage mode={mode} onModeChange={setMode} />
          )}
        </main>

        <footer className="system-footer">
          <span>
            <span className={`status-dot ${health?.status === 'ready' ? 'is-online' : ''}`} />
            {health?.status === 'ready' ? 'System Ready' : 'Connecting'}
          </span>
          <span className="footer-divider">|</span>
          <span>Qualcomm Snapdragon NPU AI Lab · Local inference</span>
          <span className="footer-build">BUILD · DETECT · ACCELERATE</span>
        </footer>
      </div>
    </div>
  )
}

export default App
