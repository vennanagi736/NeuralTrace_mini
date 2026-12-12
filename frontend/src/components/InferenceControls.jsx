import React from 'react';

export default function InferenceControls({ config, onApply, analysisConfig, onChangeAnalysisConfig }) {
  const updateField = (patch) => {
    onApply({ ...config, ...patch });
  };
  const traceMode = analysisConfig?.trace_mode || 'answer_first';
  const selectionMode = analysisConfig?.selection_mode || 'most_likely';
  const updateAnalysis = (patch) => {
    if (onChangeAnalysisConfig) {
      onChangeAnalysisConfig({ ...analysisConfig, ...patch });
    }
  };

  return (
    <section className="left-section" aria-label="Settings">
      <div className="left-section-head">
        <h3 className="left-section-title">Settings</h3>
        <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
          {config.sampling_strategy}
        </span>
      </div>

      <div className="form-group">
        <div className="form-label-row">
          <label className="form-label" htmlFor="temp-slider">Temperature</label>
          <span className="form-value mono">{config.temperature.toFixed(2)}</span>
        </div>
        <input
          id="temp-slider"
          type="range"
          className="range-input"
          min="0"
          max="2"
          step="0.05"
          value={config.temperature}
          onChange={(e) => updateField({ temperature: parseFloat(e.target.value) })}
        />
      </div>

      <div className="form-group">
        <div className="form-label-row">
          <label className="form-label" htmlFor="max-tokens-slider">Max output tokens</label>
          <span className="form-value mono">{config.max_new_tokens}</span>
        </div>
        <input
          id="max-tokens-slider"
          type="range"
          className="range-input"
          min="16"
          max="512"
          step="16"
          value={config.max_new_tokens}
          onChange={(e) => updateField({ max_new_tokens: parseInt(e.target.value, 10) })}
        />
      </div>

      <div className="form-group">
        <div className="form-label-row">
          <label className="form-label" htmlFor="sampling-strategy-select">Sampling strategy</label>
        </div>
        <select
          id="sampling-strategy-select"
          className="select-input"
          value={config.sampling_strategy}
          onChange={(e) => updateField({ sampling_strategy: e.target.value })}
        >
          <option value="sampling">Sampling (Temp + Top-K + Top-P)</option>
          <option value="greedy">Greedy (Deterministic)</option>
          <option value="top_k">Top-K sampling</option>
          <option value="top_p">Top-P (Nucleus) sampling</option>
        </select>
      </div>

      <div className="kv-grid" style={{ borderBottom: 'none', paddingBottom: 0, marginBottom: 0 }}>
        <div className="form-group" style={{ marginBottom: 0 }}>
          <div className="form-label-row">
            <label className="form-label" htmlFor="topk-input">Top-K</label>
          </div>
          <input
            id="topk-input"
            type="number"
            className="text-input mono"
            min="0"
            max="200"
            value={config.top_k}
            onChange={(e) =>
              updateField({ top_k: Math.max(0, parseInt(e.target.value || '0', 10)) })
            }
          />
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <div className="form-label-row">
            <label className="form-label" htmlFor="topp-input">Top-P</label>
          </div>
          <input
            id="topp-input"
            type="number"
            className="text-input mono"
            min="0.05"
            max="1"
            step="0.05"
            value={config.top_p}
            onChange={(e) =>
              updateField({
                top_p: Math.min(1, Math.max(0.05, parseFloat(e.target.value || '0.9'))),
              })
            }
          />
        </div>
      </div>

      <div style={{ borderTop: '1px solid var(--rule)', marginTop: 12, paddingTop: 12 }}>
        <div className="form-group">
          <div className="form-label-row">
            <label className="form-label" htmlFor="trace-mode-select">Trace mode</label>
          </div>
          <select
            id="trace-mode-select"
            className="select-input"
            value={traceMode}
            onChange={(e) => updateAnalysis({ trace_mode: e.target.value })}
          >
            <option value="answer_first">Answer-first (diagram selects)</option>
            <option value="natural">Natural (model answers freely, trace explains afterwards)</option>
          </select>
        </div>

        <div className="form-group" style={{ marginBottom: 0 }}>
          <div className="form-label-row">
            <label className="form-label" htmlFor="selection-mode-select">Selection</label>
          </div>
          <select
            id="selection-mode-select"
            className="select-input"
            value={selectionMode}
            disabled={traceMode === 'natural'}
            onChange={(e) => updateAnalysis({ selection_mode: e.target.value })}
          >
            <option value="most_likely">Most likely (default)</option>
            <option value="sample">Sample from distribution</option>
          </select>
          <div style={{ fontSize: 11.5, color: 'var(--ink-soft)', marginTop: 4 }}>
            {traceMode === 'natural'
              ? 'In Natural mode, the diagram highlights the entity chosen in the reply.'
              : selectionMode === 'sample' && (config.temperature <= 0 || config.sampling_strategy === 'greedy')
              ? 'Temperature is 0 / greedy — argmax applies.'
              : selectionMode === 'sample'
              ? 'Samples among scored candidates using their softmax distribution.'
              : 'Always picks the highest-scoring candidate before writing the reply.'}
          </div>
        </div>
      </div>
    </section>
  );
}
