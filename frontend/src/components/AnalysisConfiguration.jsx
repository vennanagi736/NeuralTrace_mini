import React from 'react';
import { Microscope, Trash2 } from 'lucide-react';

export default function AnalysisConfiguration({
  models,
  modelStatus,
  analysisConfig,
  onChange,
  onClearSession,
  numLayers,
}) {
  const caps = modelStatus?.capabilities || {};
  const maxLayerIdx = numLayers > 0 ? numLayers : 28;
  const comparisonOptions = models.filter((m) => m.id !== modelStatus?.current_model_id);

  return (
    <section className="card">
      <div className="card-header">
        <div className="card-header-left">
          <Microscope size={15} color="#1e3a8a" />
          <h3 className="card-title">3. Analysis Configuration</h3>
        </div>
      </div>

      <div className="card-body">
        <div className="form-group">
          <div className="form-label-row">
            <span className="form-label">Inspected Layer</span>
            <span className="form-value mono">
              {analysisConfig.selected_layer === 0
                ? 'Layer 0 (Embedding)'
                : `Block ${analysisConfig.selected_layer}`}
            </span>
          </div>
          <select
            className="select-input"
            value={analysisConfig.selected_layer}
            onChange={(e) =>
              onChange({ ...analysisConfig, selected_layer: parseInt(e.target.value, 10) })
            }
          >
            <option value={0}>0 — Embedding Output</option>
            {Array.from({ length: maxLayerIdx }, (_, i) => i + 1).map((idx) => (
              <option key={idx} value={idx}>
                {idx} — Transformer Block {idx}
              </option>
            ))}
          </select>
        </div>

        <div className="form-group">
          {caps.hidden_states ? (
            <label className="toggle-row">
              <span>Hidden-State Inspection</span>
              <input
                type="checkbox"
                checked={analysisConfig.inspect_hidden_states}
                onChange={(e) =>
                  onChange({ ...analysisConfig, inspect_hidden_states: e.target.checked })
                }
              />
            </label>
          ) : (
            <div className="toggle-row" style={{ color: 'var(--text-muted)' }}>
              <span>Hidden-State Inspection</span>
              <span className="badge badge-neutral">Unsupported</span>
            </div>
          )}

          {caps.attentions ? (
            <label className="toggle-row">
              <span>Attention Matrix Inspection</span>
              <input
                type="checkbox"
                checked={analysisConfig.inspect_attentions}
                onChange={(e) =>
                  onChange({ ...analysisConfig, inspect_attentions: e.target.checked })
                }
              />
            </label>
          ) : (
            <div className="toggle-row" style={{ color: 'var(--text-muted)' }}>
              <span>Attention Matrix Inspection</span>
              <span className="badge badge-neutral">Unsupported</span>
            </div>
          )}

          {caps.logits ? (
            <label className="toggle-row">
              <span>Token Probability Analysis</span>
              <input
                type="checkbox"
                checked={analysisConfig.inspect_probabilities}
                onChange={(e) =>
                  onChange({ ...analysisConfig, inspect_probabilities: e.target.checked })
                }
              />
            </label>
          ) : (
            <div className="toggle-row" style={{ color: 'var(--text-muted)' }}>
              <span>Token Probability Analysis</span>
              <span className="badge badge-neutral">Unsupported</span>
            </div>
          )}
        </div>

        <div className="form-group">
          <div className="form-label-row">
            <span className="form-label">Comparison Model</span>
          </div>
          <select
            className="select-input"
            value={analysisConfig.comparison_model_id || ''}
            onChange={(e) =>
              onChange({ ...analysisConfig, comparison_model_id: e.target.value })
            }
          >
            {comparisonOptions.length === 0 && <option value="">No secondary model</option>}
            {comparisonOptions.map((m) => (
              <option key={m.id} value={m.id}>
                {m.name} ({m.size_label})
              </option>
            ))}
          </select>
        </div>

        <button
          type="button"
          className="btn btn-secondary"
          style={{ width: '100%', marginTop: 6 }}
          onClick={onClearSession}
        >
          <Trash2 size={14} />
          <span>Clear Analysis Session</span>
        </button>
      </div>
    </section>
  );
}
