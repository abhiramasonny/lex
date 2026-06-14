export default function Sidebar({
  width,
  threads,
  activeThreadId,
  onSelectThread,
  onNewThread,
  onRemoveThread,
  onResizeStart,
}) {
  return (
    <aside className="sidebar" style={{ width }}>
      <div className="sidebar-brand">Lex</div>
      <button className="new-thread-btn" onClick={onNewThread}>
        <span style={{ fontSize: 15, fontWeight: 300 }}>+</span>
        New thread
      </button>
      <div className="threads-label">History</div>
      {threads.map((thread, index) => (
        <div
          key={thread.id}
          className={`thread-item anim-slide-in stagger-${index + 1} ${thread.id === activeThreadId ? 'active' : ''}`}
          onClick={() => onSelectThread(thread.id)}
        >
          <span className="thread-title">{thread.title}</span>
          <button
            className="thread-remove"
            onClick={(event) => {
              event.stopPropagation();
              onRemoveThread(thread.id);
            }}
            aria-label="Remove thread"
            type="button"
          >
            x
          </button>
        </div>
      ))}
      <div
        className="sidebar-resizer"
        onMouseDown={onResizeStart}
        role="separator"
        aria-orientation="vertical"
        aria-label="Resize sidebar"
      />
    </aside>
  );
}
