import React from 'react';
import { Settings as SettingsIcon, HardDrive, ShieldCheck, FlaskConical } from 'lucide-react';

export default function Settings({
  models,
  modelStatus,
  onToggleExampleMode,
  isExampleMode,
  onRefreshModels,
}) {
  const mem = modelStatus?.memory;

  return (
    <div className="page-stack">
      <div className="page-grid-2">
        <section className="card">
          <div className="card-header">
            <div className="card-header-left">
              <HardDrive size={16} color="#1e3a8a" />
              <h2 className="card-title">Local Offline Runtime & Memory</h2>
            </div>
            <button type="button" className="btn btn-secondary btn-sm" onClick={onRefreshModels}>
              Refresh Status
            </button>
          </div>
          <div className="card-body">
            <table className="data-table">
              <tbody>
                <tr><th>Active Model</th><td className="mono">{modelStatus?.current_model_id || 'None'}</td></tr>
                <tr><th>Provider</th><td className="mono">{modelStatus?.provider || '—'}</td></tr>
                <tr><th>Ollama Daemon</th><td className="mono">{modelStatus?.ollama_connected ? 'Detected (127.0.0.1:11434)' : 'Not running'}</td></tr>
                <tr><th>System RAM Total</th><td className="mono">{mem ? `${mem.system_total_gb} GB` : '—'}</td></tr>
                <tr><th>System RAM Available</th><td className="mono">{mem ? `${mem.system_available_gb} GB` : '—'}</td></tr>
                <tr><th>Backend Process RSS</th><td className="mono">{mem ? `${mem.process_rss_gb} GB` : '—'}</td></tr>
              </tbody>
            </table>
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-header-left">
              <ShieldCheck size={16} color="#1e3a8a" />
              <h2 className="card-title">Registered & Cached Local Models</h2>
            </div>
          </div>
          <div className="card-body">
            <table className="data-table">
              <thead>
                <tr><th>Model</th><th>Provider</th><th>Cached</th><th>Internals</th></tr>
              </thead>
              <tbody>
                {models.map((m) => (
                  <tr key={m.id}>
                    <td className="mono">{m.name}</td>
                    <td>{m.provider}</td>
                    <td>
                      <span className={`badge ${m.is_cached_locally ? 'badge-green' : 'badge-orange'}`}>
                        {m.is_cached_locally ? 'Local Ready' : 'Not Downloaded'}
                      </span>
                    </td>
                    <td>{m.capabilities?.hidden_states ? 'Full Tensors' : 'Text Only'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-header">
          <div className="card-header-left">
            <FlaskConical size={16} color="#b45309" />
            <h2 className="card-title">Explicitly Labelled Demonstration Mode</h2>
          </div>
          <span className={`badge ${isExampleMode ? 'badge-orange' : 'badge-neutral'}`}>
            {isExampleMode ? 'ILLUSTRATIVE EXAMPLE ACTIVE' : 'Off (Real Inference Only)'}
          </span>
        </div>
        <div className="card-body">
          <p style={{ margin: '0 0 10px', fontSize: 13, color: 'var(--text-secondary)' }}>
            NeuralTrace never fabricates neural activations or token probabilities during real
            inference. If you want to preview the layout with an explicitly watermarked illustrative
            sample before running a model, you can toggle Demonstration Mode below.
          </p>
          <button
            type="button"
            className={`btn ${isExampleMode ? 'btn-danger' : 'btn-secondary'}`}
            onClick={onToggleExampleMode}
          >
            {isExampleMode ? 'Exit Illustrative Demo Mode' : 'Load Explicitly Labelled Example Preview'}
          </button>
        </div>
      </section>
    </div>
  );
}
