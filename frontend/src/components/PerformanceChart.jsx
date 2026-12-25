import { Activity } from 'lucide-react'

function linePoints(samples, maxValue) {
  const left = 44
  const top = 14
  const width = 560
  const height = 132

  return samples
    .map((sample, index) => {
      const x =
        left + (samples.length < 2 ? width / 2 : (index / (samples.length - 1)) * width)
      const y = top + height - (sample / maxValue) * height
      return `${x},${y}`
    })
    .join(' ')
}

function PerformanceChart({ benchmark, modelKey }) {
  const model = benchmark?.models?.[modelKey]
  const cpuSamples = model?.cpu?.samples_ms ?? []
  const npuSamples = model?.npu?.samples_ms ?? []
  const values = [...cpuSamples, ...npuSamples].filter(Number.isFinite)
  const maxValue = values.length ? Math.max(...values) * 1.18 : 100
  const hasSamples = cpuSamples.length > 1 && npuSamples.length > 1

  return (
    <section className="panel performance-panel">
      <div className="panel-heading">
        <div className="panel-title">
          <span className="panel-icon red-icon">
            <Activity size={15} />
          </span>
          <h2>AI Performance Overview</h2>
        </div>
        <span className="panel-context">
          {hasSamples
            ? `${benchmark.settings.runs} measured runs`
            : 'Waiting for benchmark'}
        </span>
      </div>

      {hasSamples ? (
        <>
          <div className="chart-legend">
            <span><i className="legend-dot cpu-dot" />CPU</span>
            <span><i className="legend-dot npu-dot" />NPU</span>
          </div>
          <div className="chart-wrap">
            <svg
              className="performance-chart"
              viewBox="0 0 640 190"
              role="img"
              aria-label={`Measured CPU and NPU latency for ${modelKey}`}
              preserveAspectRatio="none"
            >
              <defs>
                <linearGradient id="cpu-area" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="#ff8a24" stopOpacity=".24" />
                  <stop offset="100%" stopColor="#ff8a24" stopOpacity="0" />
                </linearGradient>
                <linearGradient id="npu-area" x1="0" x2="0" y1="0" y2="1">
                  <stop offset="0%" stopColor="#f51c39" stopOpacity=".2" />
                  <stop offset="100%" stopColor="#f51c39" stopOpacity="0" />
                </linearGradient>
              </defs>
              {[0, 1, 2, 3].map((line) => {
                const y = 28 + line * 38
                return (
                  <g key={line}>
                    <line x1="44" x2="604" y1={y} y2={y} className="chart-gridline" />
                    <text x="8" y={y + 4} className="chart-axis-label">
                      {Math.round(maxValue * (1 - line / 3))}
                    </text>
                  </g>
                )
              })}
              <polyline
                points={`${linePoints(cpuSamples, maxValue)} 604,146 44,146`}
                className="chart-area cpu-area"
              />
              <polyline
                points={`${linePoints(npuSamples, maxValue)} 604,146 44,146`}
                className="chart-area npu-area"
              />
              <polyline
                points={linePoints(cpuSamples, maxValue)}
                className="chart-line cpu-line"
              />
              <polyline
                points={linePoints(npuSamples, maxValue)}
                className="chart-line npu-line"
              />
              <text x="42" y="174" className="chart-axis-label">Run 1</text>
              <text x="560" y="174" className="chart-axis-label">
                Run {Math.max(cpuSamples.length, npuSamples.length)}
              </text>
            </svg>
          </div>
          <div className="chart-summary">
            <span>CPU avg <strong>{model.cpu.average_ms} ms</strong></span>
            <span>NPU avg <strong>{model.npu.average_ms} ms</strong></span>
          </div>
        </>
      ) : (
        <div className="chart-empty">
          <div className="chart-empty-grid" aria-hidden="true" />
          <p>Run a benchmark to graph measured CPU and NPU samples.</p>
          <span>No synthetic performance data is shown.</span>
        </div>
      )}
    </section>
  )
}

export default PerformanceChart
