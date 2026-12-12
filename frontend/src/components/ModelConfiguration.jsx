import React, { useState, useEffect } from 'react';
import { Power, PowerOff, Loader2, AlertCircle } from 'lucide-react';

export default function ModelConfiguration({
  models,
  modelStatus,
  selectedModelId,
  onSelectModel,
  onLoadModel,
  onUnloadModel,
  isModelBusy,
  modelError,
}) {
  const [localSelection, setLocalSelection] = useState(selectedModelId || '');

  useEffect(() => {
    if (selectedModelId) setLocalSelection(selectedModelId);
  }, [selectedModelId]);

  const activeEntry = models.find(
    (m) => m.id === (localSelection || modelStatus?.current_model_id)
  );
  const isLoaded =
    modelStatus?.status === 'ready' && modelStatus?.current_model_id === localSelection;
  const status = modelStatus?.status || 'unloaded';
  const displayName = (modelStatus?.current_model_id || localSelection || '—').split('/').pop();
  const statusLabel =
    status === 'ready' ? 'Ready' : status === 'loading' ? 'Loading' : status === 'error' ? 'Error' : 'Unloaded';

  return (
    <section className="left-section" aria-label="Model configuration">
      <div className="left-section-head">
        <h3 className="left-section-title">Model</h3>
        <span className="status-inline mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
          <span className={`status-dot ${status}`} aria-hidden="true" />
          <span>{statusLabel}</span>
        </span>
      </div>

      <div className="form-group">
        <div className="form-label-row">
          <label className="form-label" htmlFor="model-select-dropdown">
            Active model ({activeEntry?.provider === 'ollama' ? 'Ollama' : 'Local offline'})
          </label>
        </div>
        <select
          id="model-select-dropdown"
          className="select-input"
          value={localSelection}
          onChange={(e) => {
            setLocalSelection(e.target.value);
            onSelectModel(e.target.value);
          }}
          disabled={isModelBusy}
        >
          {models.map((m) => (
            <option key={m.id} value={m.id}>
              {m.name} ({m.size_label}){m.is_cached_locally ? '' : ' — Not Downloaded'}
            </option>
          ))}
        </select>
      </div>

      <div className="kv-grid">
        <div>
          <div className="kv-label">Model name</div>
          <div className="kv-val mono" style={{ fontSize: 12 }}>
            {displayName}
          </div>
        </div>
        <div>
          <div className="kv-label">State</div>
          <div className="kv-val" style={{ fontSize: 12.5 }}>
            {status === 'ready' ? 'Loaded offline' : statusLabel}
          </div>
        </div>
      </div>

      {modelError && (
        <div className="notice-box notice-warn" style={{ marginBottom: 10 }}>
          <AlertCircle size={14} style={{ flexShrink: 0, marginTop: 2 }} />
          <span>{modelError}</span>
        </div>
      )}

      <div className="btn-row">
        <button
          type="button"
          className="btn btn-primary"
          style={{ flex: 1 }}
          disabled={isModelBusy || isLoaded || !localSelection}
          onClick={() => onLoadModel(localSelection)}
        >
          {isModelBusy ? <Loader2 size={14} className="spin" /> : <Power size={14} />}
          <span>{isLoaded ? 'Loaded' : isModelBusy ? 'Loading…' : 'Load'}</span>
        </button>
        <button
          type="button"
          className="btn btn-secondary"
          disabled={isModelBusy || status !== 'ready'}
          onClick={onUnloadModel}
        >
          <PowerOff size={14} />
          <span>Unload</span>
        </button>
      </div>
    </section>
  );
}
