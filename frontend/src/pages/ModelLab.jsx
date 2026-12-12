import React, { useState } from 'react';
import {
  ResponsiveContainer,
  LineChart,
  Line,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';
import { Cpu, Terminal, Layers, Wrench } from 'lucide-react';
import { api } from '../services/api';

export default function ModelLab({ modelStatus, session, layerDetail, selectedLayer, onSelectLayer }) {
  const [tokPrompt, setTokPrompt] = useState('NeuralTrace inspects transformer hidden states.');
  const [tokResult, setTokResult] = useState(null);
  const [tokError, setTokError] = useState(null);
  const [isTokenizing, setIsTokenizing] = useState(false);

  const arch = modelStatus?.architecture;
  const layerTrajectory = (session?.layer_summaries || []).map((l) => ({
    layer: l.layer_index,
    l2: l.l2_norm,
    std: l.std,
    mean: l.mean,
  }));

  const handleTokenize = async () => {
    setIsTokenizing(true);
    setTokError(null);
    try {
      const res = await api.tokenizePreview(tokPrompt, modelStatus?.current_model_id);
      setTokResult(res);
    } catch (e) {
      setTokError(e.message);
    } finally {
      setIsTokenizing(false);
    }
  };

  return (
    <div className="page-stack">
      <div className="page-grid-2">
        <section className="card">
          <div className="card-header">
            <div className="card-header-left">
              <Cpu size={16} color="#1e3a8a" />
              <h2 className="card-title">Model Architecture Inspection</h2>
            </div>
            <span className="badge badge-blue">{modelStatus?.current_model_id || 'Unloaded'}</span>
          </div>
          <div className="card-body">
            {!arch ? (
              <p style={{ color: 'var(--text-muted)', fontSize: 13 }}>
                Load a Transformers model to inspect its exact configuration parameters.
              </p>
            ) : (
              <table className="data-table">
                <tbody>
                  <tr><th>Model Type</th><td className="mono">{arch.model_type}</td></tr>
                  <tr><th>Parameter Count</th><td className="mono">{arch.parameter_count.toLocaleString()}</td></tr>
                  <tr><th>Transformer Layers</th><td className="mono">{arch.num_hidden_layers}</td></tr>
                  <tr><th>Hidden Dimension</th><td className="mono">{arch.hidden_size}</td></tr>
                  <tr><th>Attention Heads (Q)</th><td className="mono">{arch.num_attention_heads}</td></tr>
                  <tr><th>Key-Value Heads</th><td className="mono">{arch.num_key_value_heads ?? '—'}</td></tr>
                  <tr><th>Intermediate (FFN) Size</th><td className="mono">{arch.intermediate_size ?? '—'}</td></tr>
                  <tr><th>Vocabulary Size</th><td className="mono">{arch.vocab_size.toLocaleString()}</td></tr>
                  <tr><th>Context Window</th><td className="mono">{arch.max_position_embeddings?.toLocaleString() ?? '—'}</td></tr>
                  <tr><th>Precision / Device</th><td className="mono">{arch.dtype} / {arch.device}</td></tr>
                </tbody>
              </table>
            )}
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div className="card-header-left">
              <Terminal size={16} color="#1e3a8a" />
              <h2 className="card-title">Live Tokenizer & Chat-Template Inspector</h2>
            </div>
          </div>
          <div className="card-body">
            <textarea
              className="chat-textarea"
              value={tokPrompt}
              onChange={(e) => setTokPrompt(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-primary"
              style={{ marginTop: 8 }}
              disabled={isTokenizing || modelStatus?.status !== 'ready'}
              onClick={handleTokenize}
            >
              {isTokenizing ? 'Tokenizing...' : 'Tokenize with Active Model'}
            </button>
            {tokError && <div className="notice-box notice-error" style={{ marginTop: 8 }}>{tokError}</div>}
            {tokResult && (
              <div style={{ marginTop: 10 }}>
                <div style={{ fontSize: 12, color: 'var(--text-muted)', marginBottom: 6 }}>
                  {tokResult.tokens.length} total tokens (user span {tokResult.user_token_span ? '' : `${tokResult.user_token_start}..${tokResult.user_token_end}`})
                </div>
                <div className="token-chip-list" style={{ maxHeight: 170, overflowY: 'auto' }}>
                  {tokResult.tokens.map((t, i) => (
                    <span
                      key={i}
                      className={`token-chip mono ${
                        i >= tokResult.user_token_start && i < tokResult.user_token_end ? 'selected' : ''
                      }`}
                    >
                      <span>{t.replace(/\n/g, '↵') || '·'}</span>
                      <span style={{ color: 'var(--text-muted)', fontSize: 10 }}>#{tokResult.input_ids[i]}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      <section className="card">
        <div className="card-header">
          <div className="card-header-left">
            <Layers size={16} color="#1e3a8a" />
            <h2 className="card-title">Cross-Layer Activation Norm & Variance Profile</h2>
          </div>
          {session?.layer_summaries?.length > 0 && (
            <select
              className="select-input"
              style={{ width: 'auto', fontSize: 12 }}
              value={selectedLayer}
              onChange={(e) => onSelectLayer(parseInt(e.target.value, 10))}
            >
              {session.layer_summaries.map((l) => (
                <option key={l.layer_index} value={l.layer_index}>
                  {l.name}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="card-body">
          {layerTrajectory.length === 0 ? (
            <p style={{ color: 'var(--text-muted)', fontSize: 13 }}>
              Run a chat prompt in the Dashboard first to extract cross-layer hidden state norms.
            </p>
          ) : (
            <div className="page-grid-2">
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <LineChart data={layerTrajectory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                    <XAxis dataKey="layer" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} />
                    <Tooltip />
                    <Line type="monotone" dataKey="l2" name="L2 Norm" stroke="#2563eb" strokeWidth={2} />
                    <Line type="monotone" dataKey="std" name="Std Dev" stroke="#1e3a8a" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div>
                <div style={{ fontSize: 12.5, fontWeight: 700, color: 'var(--accent-navy)', marginBottom: 6 }}>
                  Top Extreme Neuron Dimensions — Layer {selectedLayer}
                </div>
                {layerDetail ? (
                  <div className="page-grid-2">
                    <table className="data-table">
                      <thead><tr><th>Dim (+)</th><th>Activation</th></tr></thead>
                      <tbody>
                        {(layerDetail.top_positive_neurons || []).map((n) => (
                          <tr key={n.dimension}><td className="mono">{n.dimension}</td><td className="mono">{n.value}</td></tr>
                        ))}
                      </tbody>
                    </table>
                    <table className="data-table">
                      <thead><tr><th>Dim (-)</th><th>Activation</th></tr></thead>
                      <tbody>
                        {(layerDetail.top_negative_neurons || []).map((n) => (
                          <tr key={n.dimension}><td className="mono">{n.dimension}</td><td className="mono">{n.value}</td></tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                    Select a layer to load its top activated neuron channels.
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      </section>

      <section className="card">
        <div className="card-header">
          <div className="card-header-left">
            <Wrench size={16} color="#1e3a8a" />
            <h2 className="card-title">Future Training & Customization Architecture (LoRA / QLoRA)</h2>
          </div>
          <span className="badge badge-neutral">Separated Module</span>
        </div>
        <div className="card-body">
          <p style={{ margin: 0, fontSize: 13, color: 'var(--text-secondary)' }}>
            Pretrained inference is strictly isolated from fine-tuning experiments. Extension schemas for
            LoRA/QLoRA adapters, custom JSONL/Parquet datasets, and checkpoint management reside in{' '}
            <code className="mono">backend/app/training/experiment_config.py</code>.
          </p>
        </div>
      </section>
    </div>
  );
}
