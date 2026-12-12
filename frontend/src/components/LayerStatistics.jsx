import React from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
} from 'recharts';

export default function LayerStatistics({
  layerSummaries,
  selectedLayer,
  onSelectLayer,
  layerDetail,
  capabilities,
}) {
  if (capabilities && !capabilities.hidden_states) {
    return (
      <section className="panel">
        <div className="panel-header">
          <h3 className="panel-title">Layer statistics</h3>
        </div>
        <div className="panel-body">
          <div className="notice-box notice-warn">
            <span>Hidden-state tensor statistics are unavailable for the active runtime.</span>
          </div>
        </div>
      </section>
    );
  }

  const current =
    layerDetail && layerDetail.layer_index === selectedLayer
      ? layerDetail
      : layerSummaries?.find((l) => l.layer_index === selectedLayer) || layerSummaries?.[0];

  const histData =
    current?.histogram_bins?.map((bin, idx) => ({
      bin: bin.toFixed(2),
      count: current.histogram_counts[idx],
    })) || [];

  return (
    <section className="panel">
      <div className="panel-header">
        <h3 className="panel-title">Layer statistics</h3>
        {layerSummaries?.length > 0 && (
          <select
            className="select-input"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12.5 }}
            value={selectedLayer}
            onChange={(e) => onSelectLayer(parseInt(e.target.value, 10))}
            aria-label="Select layer statistics"
          >
            {layerSummaries.map((l) => (
              <option key={l.layer_index} value={l.layer_index}>
                {l.layer_index === 0 ? 'Embedding (L0)' : `Block ${l.layer_index}`}
              </option>
            ))}
          </select>
        )}
      </div>

      <div className="panel-body">
        {!current ? (
          <div style={{ color: 'var(--ink-soft)', fontSize: 13 }}>
            Run inference on the Dashboard to inspect hidden-state tensor dimensions and activation distributions.
          </div>
        ) : (
          <>
            <div style={{ fontSize: 13, marginBottom: 10, color: 'var(--ink-soft)' }}>
              <strong style={{ color: 'var(--ink)' }}>{current.name}</strong> · tensor shape{' '}
              <span className="mono" style={{ color: 'var(--ink)' }}>[{current.shape.join(' × ')}]</span>
            </div>

            <div className="stats-row" style={{ marginBottom: 12 }}>
              <div className="stat-cell">
                <div className="kv-label">Mean</div>
                <div className="kv-val mono">{current.mean}</div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">Std dev</div>
                <div className="kv-val mono">{current.std}</div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">Min</div>
                <div className="kv-val mono">{current.min}</div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">Max</div>
                <div className="kv-val mono">{current.max}</div>
              </div>
            </div>

            <div style={{ fontSize: 12.5, fontWeight: 500, color: 'var(--ink-soft)', marginBottom: 6 }}>
              Activation distribution ({current.name})
            </div>
            <div style={{ width: '100%', height: 160 }}>
              <ResponsiveContainer>
                <BarChart data={histData} margin={{ top: 4, right: 8, left: -16, bottom: 2 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" />
                  <XAxis dataKey="bin" tick={{ fontSize: 10, fill: 'var(--ink-soft)' }} interval={2} />
                  <YAxis tick={{ fontSize: 10, fill: 'var(--ink-soft)' }} />
                  <Tooltip
                    contentStyle={{
                      background: 'var(--surface)',
                      border: '1px solid var(--rule)',
                      borderRadius: 6,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="count" name="Neuron count" fill="var(--hidden)" radius={[2, 2, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
