function MetricCard({ label, value, hint, icon: Icon, tone = 'red' }) {
  return (
    <article className={`metric-card tone-${tone}`}>
      <div className="metric-icon">
        <Icon size={18} strokeWidth={2} aria-hidden="true" />
      </div>
      <div className="metric-copy">
        <span className="metric-label">{label}</span>
        <strong className="metric-value">{value}</strong>
        {hint && <span className="metric-hint">{hint}</span>}
      </div>
    </article>
  )
}

export default MetricCard
