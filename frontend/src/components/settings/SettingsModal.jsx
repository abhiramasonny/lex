export default function SettingsModal({
  open,
  onClose,
  modelOptions,
  activeModelId,
  onSelectModel,
  temperature,
  onTemperatureChange,
  maxTokens,
  onMaxTokensChange,
}) {
  if (!open) return null;

  const displayTemperature = Number.isFinite(temperature) ? temperature : 0.0;

  return (
    <div className="settings-backdrop" onClick={onClose}>
      <div className="settings-panel anim-fade-up" onClick={(event) => event.stopPropagation()}>
        <div className="settings-hero">
          <div className="settings-bar">
            <span className="settings-pill">Studio</span>
            <button
              className="settings-close"
              type="button"
              aria-label="Close settings"
              onClick={onClose}
            >
              Close
            </button>
          </div>
          <h2 className="settings-title">Model studio</h2>
          <p className="settings-subtitle">Tune how the assistant behaves for this session.</p>
        </div>

        <div className="settings-content">
          <section className="settings-section">
            <div className="settings-section-head">
              <h3 className="settings-section-title">Models</h3>
              <p className="settings-section-desc">Pick an engine for responses and research.</p>
            </div>
            <div className="model-grid">
              {modelOptions.length === 0 ? (
                <div className="settings-empty">No models available.</div>
              ) : (
                modelOptions.map((model) => (
                  <button
                    key={model}
                    type="button"
                    className={`model-card ${model === activeModelId ? 'active' : ''}`}
                    onClick={() => onSelectModel(model)}
                    aria-pressed={model === activeModelId}
                  >
                    <div className="model-card-header">
                      <span className="model-name">{model}</span>
                      {model === activeModelId ? (
                        <span className="model-chip">Active</span>
                      ) : null}
                    </div>
                    <p className="model-desc">Balanced for general legal research.</p>
                  </button>
                ))
              )}
            </div>
          </section>

          <section className="settings-section settings-section-compact">
            <div className="settings-section-head">
              <h3 className="settings-section-title">Generation</h3>
              <p className="settings-section-desc">Control creativity and response length.</p>
            </div>

            <div className="settings-fields">
              <div className="settings-field">
                <label className="settings-label" htmlFor="temperature">
                  Temperature
                </label>
                <div className="temp-control">
                  <input
                    id="temperature"
                    className="temp-slider"
                    type="range"
                    min="0"
                    max="2"
                    step="0.1"
                    value={displayTemperature}
                    onChange={(event) => onTemperatureChange(Number(event.target.value))}
                  />
                  <input
                    className="temp-value"
                    type="number"
                    min="0"
                    max="2"
                    step="0.1"
                    value={displayTemperature}
                    onChange={(event) => onTemperatureChange(Number(event.target.value))}
                  />
                </div>
                <p className="settings-hint">Lower keeps answers steady. Higher explores alternatives.</p>
              </div>

              <div className="settings-field">
                <label className="settings-label" htmlFor="maxTokens">
                  Max tokens
                </label>
                <input
                  id="maxTokens"
                  className="settings-input"
                  type="number"
                  min="1"
                  placeholder="Default"
                  value={maxTokens ?? ''}
                  onChange={(event) => {
                    const nextValue = event.target.value;
                    onMaxTokensChange(nextValue === '' ? null : Number(nextValue));
                  }}
                />
                <p className="settings-hint">Leave empty for the model default.</p>
              </div>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
