import { CheckCircle2, Cpu, MoonStar, Settings2 } from 'lucide-react'
import SelectMenu from '../components/SelectMenu.jsx'

function SettingsPage({ mode, onModeChange }) {
  const reducedMotion = window.matchMedia(
    '(prefers-reduced-motion: reduce)',
  ).matches

  return (
    <div className="workspace-page">
      <div className="page-heading">
        <div>
          <p className="page-eyebrow">STUDIO PREFERENCES</p>
          <h2>Settings</h2>
          <p>These controls change the frontend's actual inference selection and display behavior.</p>
        </div>
      </div>
      <section className="panel settings-list">
        <div className="setting-row">
          <span className="setting-icon"><Cpu size={17} /></span>
          <div><strong>Default execution mode</strong><p>Saved locally in this browser and used for inference requests.</p></div>
          <SelectMenu
            ariaLabel="Default execution mode"
            className="settings-mode-select"
            value={mode}
            options={[
              {
                value: 'npu',
                label: 'Qualcomm NPU · strict QNN',
                description: 'No CPU EP fallback',
              },
              {
                value: 'cpu',
                label: 'CPUExecutionProvider',
                description: 'CPU reference mode',
              },
            ]}
            onChange={onModeChange}
          />
        </div>
        <div className="setting-row">
          <span className="setting-icon"><MoonStar size={17} /></span>
          <div><strong>Reduced motion</strong><p>Smooth scrolling and ambient animation follow your operating system preference.</p></div>
          <span className="setting-value"><CheckCircle2 size={14} /> {reducedMotion ? 'Enabled by system' : 'Not requested by system'}</span>
        </div>
        <div className="setting-row">
          <span className="setting-icon"><Settings2 size={17} /></span>
          <div><strong>Inference data</strong><p>Images are sent only to this locally hosted FastAPI service.</p></div>
          <span className="setting-value">Local only</span>
        </div>
      </section>
    </div>
  )
}

export default SettingsPage
