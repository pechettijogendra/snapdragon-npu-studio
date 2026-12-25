import {
  Boxes,
  Camera,
  ChartLine,
  ChevronLeft,
  ChevronRight,
  Cpu,
  Image,
  LayoutDashboard,
  ScanLine,
  Settings,
} from 'lucide-react'

const navItems = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'classification', label: 'Image Classification', icon: Image },
  { id: 'detection', label: 'YOLO Detection', icon: ScanLine },
  { id: 'webcam', label: 'Live Webcam', icon: Camera },
  { id: 'models', label: 'Model Library', icon: Boxes },
  { id: 'benchmark', label: 'Benchmark Lab', icon: ChartLine },
  { id: 'monitor', label: 'NPU Monitor', icon: Cpu },
  { id: 'settings', label: 'Settings', icon: Settings },
]

function Sidebar({ activePage, collapsed, health, onNavigate, onToggle }) {
  const ready = health?.status === 'ready'

  return (
    <aside className="sidebar">
      <div className="sidebar-brand">
        <div className="sidebar-brand-mark" aria-hidden="true">
          <img src="/brand/snapdragon-logo.png" alt="" />
        </div>
        {!collapsed && (
          <div className="sidebar-brand-copy">
            <strong>Snapdragon</strong>
            <strong>NPU Studio</strong>
            <span>Intelligence at the Edge</span>
          </div>
        )}
      </div>

      <nav className="sidebar-nav" aria-label="Main navigation">
        {navItems.map(({ id, label, icon: Icon }) => (
          <button
            className={`nav-item ${activePage === id ? 'is-active' : ''}`}
            key={id}
            type="button"
            title={collapsed ? label : undefined}
            aria-current={activePage === id ? 'page' : undefined}
            onClick={() => onNavigate(id)}
          >
            <Icon size={17} strokeWidth={1.9} aria-hidden="true" />
            {!collapsed && <span>{label}</span>}
          </button>
        ))}
      </nav>

      {!collapsed && (
        <div className="sidebar-promo">
          <div className="promo-orbit" aria-hidden="true">
            <Cpu size={25} />
          </div>
          <p>On-device intelligence</p>
          <span>Private · Local · Accelerated</span>
        </div>
      )}

      <div className="sidebar-bottom">
        <div className="sidebar-ready">
          <span className={`status-dot ${ready ? 'is-online' : ''}`} />
          {!collapsed && <span>{ready ? 'System Ready' : 'Connecting'}</span>}
        </div>
        <button
          className="collapse-button"
          type="button"
          onClick={onToggle}
          aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
        >
          {collapsed ? <ChevronRight size={16} /> : <ChevronLeft size={16} />}
          {!collapsed && <span>Collapse</span>}
        </button>
      </div>
    </aside>
  )
}

export default Sidebar
