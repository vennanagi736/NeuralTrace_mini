import React, { useState } from 'react';

export default function AttentionHeatmap({
  attentionData,
  selectedAttnLayer,
  selectedHead,
  numLayers,
  numHeads,
  onSelectAttnLayer,
  onSelectHead,
  capabilities,
}) {
  const [hoveredCell, setHoveredCell] = useState(null);

  if (capabilities && !capabilities.attentions) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Attention weights</h3>
        </div>
        <div className="panel-body">
          <div className="notice-box notice-warn">
            <span>
              Attention matrices are unavailable for this session or runtime.
            </span>
          </div>
        </div>
      </section>
    );
  }

  const tokens = attentionData?.tokens || [];
  const matrix = attentionData?.matrix || [];
  const maxShow = 24;
  const offset = Math.max(0, tokens.length - maxShow);
  const viewTokens = tokens.slice(offset);
  const viewMatrix = matrix.slice(offset).map((row) => row.slice(offset));

  return (
    <section className="panel">
      <div className="panel-header">
        <h3 className="panel-title">Attention weights</h3>
        <div style={{ display: 'flex', gap: 6 }}>
          <select
            className="select-input"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
            value={selectedAttnLayer}
            onChange={(e) => onSelectAttnLayer(parseInt(e.target.value, 10))}
            disabled={!attentionData}
            aria-label="Attention block"
          >
            {Array.from({ length: numLayers || 28 }, (_, i) => (
              <option key={i} value={i}>
                Block {i + 1}
              </option>
            ))}
          </select>
          <select
            className="select-input"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
            value={selectedHead}
            onChange={(e) => onSelectHead(parseInt(e.target.value, 10))}
            disabled={!attentionData}
            aria-label="Attention head"
          >
            <option value={-1}>Mean (all heads)</option>
            {Array.from({ length: numHeads || 12 }, (_, i) => (
              <option key={i} value={i}>
                Head {i}
              </option>
            ))}
          </select>
        </div>
      </div>

      <div className="panel-body">
        {!attentionData ? (
          <div style={{ color: 'var(--ink-soft)', fontSize: 13 }}>
            Run a prompt on the Dashboard to inspect token-to-token attention weights.
          </div>
        ) : (
          <>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 8, color: 'var(--ink-soft)' }}>
              <span>
                Showing {viewTokens.length} tokens ({attentionData.head_label}, block {selectedAttnLayer + 1})
              </span>
              {hoveredCell && (
                <span className="mono" style={{ color: 'var(--accent)', fontWeight: 600 }}>
                  {JSON.stringify(hoveredCell.q)} → {JSON.stringify(hoveredCell.k)}: {(hoveredCell.w * 100).toFixed(1)}%
                </span>
              )}
            </div>

            <div className="heatmap-scroll">
              <table style={{ borderCollapse: 'collapse', fontSize: 10.5 }}>
                <thead>
                  <tr>
                    <th style={{ padding: 2 }} />
                    {viewTokens.map((tok, j) => (
                      <th
                        key={j}
                        title={tok}
                        className="mono"
                        style={{
                          padding: '2px 3px',
                          maxWidth: 36,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          color: 'var(--ink-soft)',
                          fontWeight: 500,
                        }}
                      >
                        {tok.replace(/\n/g, '↵').trim() || '·'}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {viewMatrix.map((row, i) => (
                    <tr key={i}>
                      <td
                        className="mono"
                        title={viewTokens[i]}
                        style={{
                          padding: '2px 6px',
                          maxWidth: 70,
                          overflow: 'hidden',
                          textOverflow: 'ellipsis',
                          whiteSpace: 'nowrap',
                          color: 'var(--ink)',
                          fontWeight: 500,
                        }}
                      >
                        {viewTokens[i].replace(/\n/g, '↵').trim() || '·'}
                      </td>
                      {row.map((weight, j) => {
                        const alpha = Math.min(1, Math.max(0.05, weight));
                        return (
                          <td
                            key={j}
                            onMouseEnter={() =>
                              setHoveredCell({ q: viewTokens[i], k: viewTokens[j], w: weight })
                            }
                            style={{
                              width: 18,
                              height: 18,
                              backgroundColor: `rgba(31, 122, 107, ${alpha})`,
                              border: '1px solid var(--paper)',
                            }}
                            title={`${viewTokens[i]} → ${viewTokens[j]}: ${weight}`}
                          />
                        );
                      })}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div style={{ marginTop: 8, fontSize: 12, color: 'var(--ink-soft)' }}>
              {attentionData.note}
            </div>
          </>
        )}
      </div>
    </section>
  );
}
