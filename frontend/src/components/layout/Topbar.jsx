export default function Topbar({
  title,
  isEmpty,
  activeModelName,
  onToggleSidebar,
  onOpenSettings,
}) {
  return (
    <header className="topbar">
      <button className="menu-btn" onClick={onToggleSidebar}>
        <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round">
          <line x1="3" y1="6" x2="21" y2="6" /><line x1="3" y1="12" x2="15" y2="12" /><line x1="3" y1="18" x2="18" y2="18" />
        </svg>
      </button>
      {!isEmpty && <span className="topbar-title">{title}</span>}
      <div className="topbar-spacer" />
      <button className="model-pill" onClick={onOpenSettings} type="button">
        <span className="model-pill-label">Model</span>
        <span className="model-pill-value">{activeModelName}</span>
      </button>
    </header>
  );
}
