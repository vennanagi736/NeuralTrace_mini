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
import { api } from '../services/api';
import LayerStatistics from '../components/LayerStatistics';
import AttentionHeatmap from '../components/AttentionHeatmap';
import PredictionGraph from '../components/PredictionGraph';

export default function NeuralNetworkExplorer({
  modelStatus,
  session,
  layerDetail,
  selectedLayer,
  onSelectLayer,
  attentionData,
  selectedAttnLayer,
  selectedHead,
  onSelectAttnLayer,
  onSelectHead,
}) {
  const [tokPrompt, setTokPrompt] = useState(
    session?.prompt || 'Which is the most famous car in India?'
  );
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
        <section className="panel">
          <div className="panel-header">
            <h1 className="panel-title">Model architecture</h1>
            <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
              {modelStatus?.current_model_id || 'Unloaded'}
            </span>
          </div>
          <div className="panel-body">
            {!arch ? (
              <p style={{ color: 'var(--ink-soft)', fontSize: 13.5, margin: 0 }}>
                Load a local Transformers model on the Dashboard to inspect its architecture.
              </p>
            ) : (
              <table className="data-table">
                <tbody>
                  <tr><th>Model type</th><td className="mono">{arch.model_type}</td></tr>
                  <tr><th>Transformer blocks</th><td className="mono">{arch.num_hidden_layers}</td></tr>
                  <tr><th>Hidden dimension</th><td className="mono">{arch.hidden_size}</td></tr>
                  <tr><th>Attention heads (Q / KV)</th><td className="mono">{arch.num_attention_heads} / {arch.num_key_value_heads ?? '—'}</td></tr>
                  <tr><th>Intermediate (FFN) size</th><td className="mono">{arch.intermediate_size ?? '—'}</td></tr>
                  <tr><th>Vocabulary size</th><td className="mono">{arch.vocab_size.toLocaleString()}</td></tr>
                  <tr><th>Parameter count</th><td className="mono">{arch.parameter_count.toLocaleString()}</td></tr>
                  <tr><th>Precision / device</th><td className="mono">{arch.dtype} / {arch.device}</td></tr>
                </tbody>
              </table>
            )}
          </div>
        </section>

        <section className="panel">
          <div className="panel-header">
            <h2 className="panel-title">Tokenizer and token IDs</h2>
          </div>
          <div className="panel-body">
            <textarea
              className="chat-textarea"
              style={{ borderRight: '1px solid var(--rule)', borderRadius: 'var(--radius)', width: '100%', height: 64 }}
              value={tokPrompt}
              onChange={(e) => setTokPrompt(e.target.value)}
              aria-label="Prompt to tokenize"
            />
            <button
              type="button"
              className="btn btn-primary"
              style={{ marginTop: 10 }}
              disabled={isTokenizing || modelStatus?.status !== 'ready'}
              onClick={handleTokenize}
            >
              {isTokenizing ? 'Tokenizing…' : 'Inspect tokens'}
            </button>
            {tokError && (
              <div className="notice-box notice-warn" style={{ marginTop: 10 }}>
                {tokError}
              </div>
            )}
            {tokResult && (
              <div style={{ marginTop: 12 }}>
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 6 }}>
                  {tokResult.tokens.length} total tokens (user span: {tokResult.user_token_start}..{tokResult.user_token_end})
                </div>
                <div className="token-chip-list" style={{ maxHeight: 150, overflowY: 'auto' }}>
                  {tokResult.tokens.map((t, i) => (
                    <span
                      key={i}
                      className={`token-chip mono ${
                        i >= tokResult.user_token_start && i < tokResult.user_token_end ? 'selected' : ''
                      }`}
                    >
                      <span>{t.replace(/\n/g, '↵') || '·'}</span>
                      <span style={{ color: 'var(--ink-soft)', fontSize: 10.5 }}>#{tokResult.input_ids[i]}</span>
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        </section>
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Hidden-state trajectory across blocks</h2>
          {session?.layer_summaries?.length > 0 && (
            <select
              className="select-input"
              style={{ width: 'auto', fontSize: 12.5 }}
              value={selectedLayer}
              onChange={(e) => onSelectLayer(parseInt(e.target.value, 10))}
              aria-label="Select transformer block"
            >
              {session.layer_summaries.map((l) => (
                <option key={l.layer_index} value={l.layer_index}>
                  {l.name}
                </option>
              ))}
            </select>
          )}
        </div>
        <div className="panel-body">
          {layerTrajectory.length === 0 ? (
            <p style={{ color: 'var(--ink-soft)', fontSize: 13.5, margin: 0 }}>
              Send a message in the Dashboard chat first to extract cross-layer hidden-state norms and top activated dimensions.
            </p>
          ) : (
            <div className="page-grid-2">
              <div style={{ width: '100%', height: 240 }}>
                <ResponsiveContainer>
                  <LineChart data={layerTrajectory}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" />
                    <XAxis dataKey="layer" tick={{ fontSize: 11, fill: 'var(--ink-soft)' }} />
                    <YAxis tick={{ fontSize: 11, fill: 'var(--ink-soft)' }} />
                    <Tooltip
                      contentStyle={{
                        background: 'var(--surface)',
                        border: '1px solid var(--rule)',
                        borderRadius: 6,
                        fontSize: 12,
                      }}
                    />
                    <Line type="monotone" dataKey="l2" name="L2 norm" stroke="var(--hidden)" strokeWidth={2} />
                    <Line type="monotone" dataKey="std" name="Std dev" stroke="var(--accent)" strokeWidth={2} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
              <div>
                <div style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink)', marginBottom: 8 }}>
                  Top extreme neuron dimensions — {selectedLayer === 0 ? 'Embedding (L0)' : `Block ${selectedLayer}`}
                </div>
                {layerDetail ? (
                  <div className="page-grid-2">
                    <table className="data-table">
                      <thead><tr><th>Dim (+)</th><th>Activation</th></tr></thead>
                      <tbody>
                        {(layerDetail.top_positive_neurons || []).map((n) => (
                          <tr key={n.dimension}>
                            <td className="mono">{n.dimension}</td>
                            <td className="mono">{n.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    <table className="data-table">
                      <thead><tr><th>Dim (-)</th><th>Activation</th></tr></thead>
                      <tbody>
                        {(layerDetail.top_negative_neurons || []).map((n) => (
                          <tr key={n.dimension}>
                            <td className="mono">{n.dimension}</td>
                            <td className="mono">{n.value}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                ) : (
                  <p style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                    Select a block to inspect its top positive and negative neuron dimensions.
                  </p>
                )}
              </div>
            </div>
          )}
        </div>
      </section>

      <div className="page-grid-2">
        <LayerStatistics
          layerSummaries={session?.layer_summaries}
          selectedLayer={selectedLayer}
          onSelectLayer={onSelectLayer}
          layerDetail={layerDetail}
          capabilities={session?.capabilities}
        />

        <AttentionHeatmap
          attentionData={attentionData}
          selectedAttnLayer={selectedAttnLayer}
          selectedHead={selectedHead}
          numLayers={arch?.num_hidden_layers}
          numHeads={arch?.num_attention_heads}
          onSelectAttnLayer={onSelectAttnLayer}
          onSelectHead={onSelectHead}
          capabilities={session?.capabilities}
        />
      </div>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Output token predictions (step-by-step)</h2>
        </div>
        <div className="panel-body">
          <PredictionGraph
            steps={session?.generation_steps || []}
            capabilities={session?.capabilities}
          />
        </div>
      </section>

      <div className="notice-box">
        <div>
          <strong>Inspection scope and limitations:</strong> Hidden-state statistics and neuron
          extremes are computed directly from PyTorch tensors at the inspected token position.
          Attention matrices reflect prefill prompt self-attention weights (decode steps use KV
          caching without storing full per-step matrices). Individual dimensions in a transformer
          are distributed representations rather than isolated concepts. If an Ollama model is
          selected, internal tensors and logits are unavailable and marked accordingly.
        </div>
      </div>
    </div>
  );
}
