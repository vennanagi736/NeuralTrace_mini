import React from 'react';
import { Power, PowerOff, RefreshCw, Loader2 } from 'lucide-react';

export default function ModelInformation({
  models,
  modelStatus,
  selectedModelId,
  onLoadModel,
  onUnloadModel,
  isModelBusy,
  onRefreshModels,
}) {
  const arch = modelStatus?.architecture;
  const mem = modelStatus?.memory;
  const status = modelStatus?.status || 'unloaded';
  const currentId = modelStatus?.current_model_id;
  const activeEntry = models.find((m) => m.id === (currentId || selectedModelId));
  const modelName = currentId ? currentId.split('/').pop() : activeEntry?.name || 'None loaded';
  const statusText =
    status === 'ready' ? 'Loaded and ready (offline)' : status === 'loading' ? 'Loading' : 'Unloaded';

  return (
    <div className="page-stack">
      <div className="page-grid-2">
        <section className="panel">
          <div className="panel-header">
            <h1 className="panel-title">Model information</h1>
            <span className="status-inline mono" style={{ fontSize: 12.5 }}>
              <span className={`status-dot ${status}`} aria-hidden="true" />
              <span>{status === 'ready' ? 'Ready' : status}</span>
            </span>
          </div>
          <div className="panel-body">
            <table className="data-table">
              <tbody>
                <tr>
                  <th>Model name</th>
                  <td className="mono">{modelName}</td>
                </tr>
                <tr>
                  <th>Model identifier</th>
                  <td className="mono">{currentId || '—'}</td>
                </tr>
                <tr>
                  <th>Architecture</th>
                  <td className="mono">
                    {arch
                      ? `${arch.model_type} (${arch.num_attention_heads} Q heads / ${arch.num_key_value_heads ?? '—'} KV heads)`
                      : activeEntry?.family || '—'}
                  </td>
                </tr>
                <tr>
                  <th>Transformer blocks</th>
                  <td className="mono">{arch?.num_hidden_layers ?? '—'}</td>
                </tr>
                <tr>
                  <th>Hidden dimension</th>
                  <td className="mono">{arch?.hidden_size ?? '—'}</td>
                </tr>
                <tr>
                  <th>Vocabulary size</th>
                  <td className="mono">{arch?.vocab_size ? arch.vocab_size.toLocaleString() : '—'}</td>
                </tr>
                <tr>
                  <th>Parameter count</th>
                  <td className="mono">
                    {arch?.parameter_count ? arch.parameter_count.toLocaleString() : activeEntry?.size_label || '—'}
                  </td>
                </tr>
                <tr>
                  <th>Loading status</th>
                  <td style={{ fontWeight: 600, color: status === 'ready' ? 'var(--accent)' : 'var(--ink)' }}>
                    {statusText}
                  </td>
                </tr>
                {arch && (
                  <>
                    <tr>
                      <th>Intermediate (FFN) size</th>
                      <td className="mono">{arch.intermediate_size?.toLocaleString() ?? '—'}</td>
                    </tr>
                    <tr>
                      <th>Max context window</th>
                      <td className="mono">{arch.max_position_embeddings?.toLocaleString() ?? '—'}</td>
                    </tr>
                    <tr>
                      <th>Precision / device</th>
                      <td className="mono">{arch.dtype} / {arch.device}</td>
                    </tr>
                  </>
                )}
              </tbody>
            </table>

            {!arch && (
              <div className="notice-box" style={{ marginTop: 12 }}>
                <span>
                  Load a local Transformers model to inspect its transformer block count, hidden dimension, vocabulary size, and parameter count.
                </span>
              </div>
            )}
          </div>
        </section>

        <div className="page-stack">
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Local runtime and memory</h2>
              <button type="button" className="btn btn-secondary btn-sm" onClick={onRefreshModels}>
                <RefreshCw size={12} />
                <span>Refresh</span>
              </button>
            </div>
            <div className="panel-body">
              <table className="data-table">
                <tbody>
                  <tr><th>Provider</th><td className="mono">{modelStatus?.provider || '—'}</td></tr>
                  <tr><th>Ollama daemon</th><td className="mono">{modelStatus?.ollama_connected ? 'Detected (127.0.0.1:11434)' : 'Not running'}</td></tr>
                  <tr><th>System RAM total</th><td className="mono">{mem ? `${mem.system_total_gb} GB` : '—'}</td></tr>
                  <tr><th>System RAM available</th><td className="mono">{mem ? `${mem.system_available_gb} GB` : '—'}</td></tr>
                  <tr><th>Backend process RSS</th><td className="mono">{mem ? `${mem.process_rss_gb} GB` : '—'}</td></tr>
                </tbody>
              </table>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">Available local models</h2>
            </div>
            <div className="panel-body">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Model</th>
                    <th>Size</th>
                    <th>Cache</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {models.map((m) => {
                    const isThisLoaded = currentId === m.id && status === 'ready';
                    return (
                      <tr key={m.id}>
                        <td className="mono">{m.name}</td>
                        <td className="mono">{m.size_label}</td>
                        <td style={{ color: m.is_cached_locally ? 'var(--accent)' : 'var(--warm)' }}>
                          {m.is_cached_locally ? 'Cached' : 'Not downloaded'}
                        </td>
                        <td>
                          {isThisLoaded ? (
                            <button
                              type="button"
                              className="btn btn-secondary btn-sm"
                              disabled={isModelBusy}
                              onClick={onUnloadModel}
                            >
                              <PowerOff size={12} />
                              <span>Unload</span>
                            </button>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-primary btn-sm"
                              disabled={isModelBusy || !m.is_cached_locally}
                              onClick={() => onLoadModel(m.id)}
                            >
                              {isModelBusy ? <Loader2 size={12} className="spin" /> : <Power size={12} />}
                              <span>Load</span>
                            </button>
                          )}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
