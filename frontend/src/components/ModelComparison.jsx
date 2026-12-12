import React, { useState, useEffect } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { GitCompare, Play, Loader2, Info, AlertCircle } from 'lucide-react';

export default function ModelComparison({
  models,
  defaultPrompt,
  inferenceConfig,
  onRunComparison,
  comparisonResult,
  isComparing,
  comparisonError,
  compact = false,
}) {
  const cachedModels = models.filter((m) => m.provider === 'transformers' && m.is_cached_locally);
  const [prompt, setPrompt] = useState(
    defaultPrompt || 'Explain in two sentences why transformers use attention.'
  );
  const [selectedIds, setSelectedIds] = useState([]);

  useEffect(() => {
    if (defaultPrompt) setPrompt(defaultPrompt);
  }, [defaultPrompt]);

  useEffect(() => {
    if (selectedIds.length === 0 && cachedModels.length >= 2) {
      setSelectedIds([cachedModels[0].id, cachedModels[1].id]);
    } else if (selectedIds.length === 0 && cachedModels.length === 1) {
      setSelectedIds([cachedModels[0].id]);
    }
  }, [models]);

  const toggleModel = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  const chartData =
    comparisonResult?.models
      ?.filter((m) => !m.error)
      .map((m) => ({
        name: m.model_id.split('/').pop(),
        tps: m.metrics.tokens_per_second,
        totalSec: Number((m.metrics.total_time_ms / 1000).toFixed(2)),
        outputTokens: m.output_token_count,
      })) || [];

  return (
    <div>
      <div className="form-group">
        <div className="form-label-row">
          <span className="form-label">Comparison Prompt</span>
        </div>
        <textarea
          className="chat-textarea"
          style={{ minHeight: compact ? 48 : 66 }}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Enter a prompt to run identically across selected local models..."
        />
      </div>

      <div className="form-group">
        <div className="form-label-row">
          <span className="form-label">Select Local Models (min 2)</span>
        </div>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {models.map((m) => {
            const disabled = !m.is_cached_locally || m.provider !== 'transformers';
            const checked = selectedIds.includes(m.id);
            return (
              <label
                key={m.id}
                className={`token-chip ${checked ? 'selected' : ''}`}
                style={{ opacity: disabled ? 0.5 : 1, cursor: disabled ? 'not-allowed' : 'pointer' }}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  disabled={disabled}
                  onChange={() => toggleModel(m.id)}
                />
                <span>{m.name}</span>
              </label>
            );
          })}
        </div>
      </div>

      <button
        type="button"
        className="btn btn-primary"
        style={{ width: '100%', marginBottom: 10 }}
        disabled={isComparing || selectedIds.length < 2 || !prompt.trim()}
        onClick={() => onRunComparison(prompt, selectedIds, { ...inferenceConfig, max_new_tokens: Math.min(inferenceConfig.max_new_tokens, 64) })}
      >
        {isComparing ? <Loader2 size={14} className="spin" /> : <Play size={14} />}
        <span>{isComparing ? 'Executing Models Sequentially...' : 'Run Multi-Model Comparison'}</span>
      </button>

      {comparisonError && (
        <div className="notice-box notice-error" style={{ marginBottom: 10 }}>
          <AlertCircle size={14} />
          <span>{comparisonError}</span>
        </div>
      )}

      {comparisonResult && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div className="notice-box notice-info">
            <Info size={15} style={{ flexShrink: 0, marginTop: 1 }} />
            <span>{comparisonResult.comparability_note}</span>
          </div>

          {chartData.length > 0 && (
            <div style={{ width: '100%', height: 150 }}>
              <ResponsiveContainer>
                <BarChart data={chartData} margin={{ top: 6, right: 16, left: -12, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="tps" name="Tokens / sec" fill="#2563eb" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          {comparisonResult.pairwise?.map((pair, idx) => (
            <div key={idx} className="kv-box" style={{ background: '#ffffff' }}>
              <div className="kv-label">
                {pair.model_a.split('/').pop()} vs {pair.model_b.split('/').pop()}
              </div>
              <div style={{ fontSize: 12, marginTop: 4, display: 'flex', flexWrap: 'wrap', gap: 8 }}>
                <span className="badge badge-blue">
                  Text Similarity: {(pair.surface_similarity.sequence_similarity * 100).toFixed(1)}%
                </span>
                <span className="badge badge-neutral">
                  Word Jaccard: {(pair.surface_similarity.word_jaccard * 100).toFixed(1)}%
                </span>
                {pair.distribution_comparison.distributions_comparable ? (
                  <>
                    <span className="badge badge-green">
                      Comparable Vocab — Step0 JS Div: {pair.distribution_comparison.step0_js_divergence_bits} bits
                    </span>
                    <span className="badge badge-neutral">
                      Top-K Overlap: {pair.distribution_comparison.step0_top_k_overlap}/8
                    </span>
                  </>
                ) : (
                  <span className="badge badge-orange">
                    Incompatible Vocab/Arch: {pair.distribution_comparison.reason}
                  </span>
                )}
              </div>
            </div>
          ))}

          <div style={{ display: 'grid', gridTemplateColumns: compact ? '1fr' : '1fr 1fr', gap: 10 }}>
            {comparisonResult.models.map((m) => (
              <div key={m.model_id} className="card" style={{ padding: 10 }}>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 6 }}>
                  <strong style={{ fontSize: 12.5, color: 'var(--accent-navy)' }}>
                    {m.model_id.split('/').pop()}
                  </strong>
                  {m.metrics && (
                    <span className="badge badge-neutral mono">
                      {m.metrics.tokens_per_second} tok/s • {(m.metrics.parameter_count / 1e9).toFixed(2)}B
                    </span>
                  )}
                </div>
                {m.error ? (
                  <div className="notice-box notice-error">{m.error}</div>
                ) : (
                  <>
                    <div style={{ fontSize: 12.5, whiteSpace: 'pre-wrap', marginBottom: 6 }}>
                      {m.response}
                    </div>
                    <div style={{ fontSize: 11, color: 'var(--text-muted)' }}>
                      TTFT: {m.metrics.ttft_ms}ms | Total: {(m.metrics.total_time_ms / 1000).toFixed(2)}s |
                      Out Tokens: {m.output_token_count} | RSS: {m.metrics.process_rss_gb} GB
                    </div>
                  </>
                )}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
