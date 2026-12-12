import React from 'react';
import { Gauge } from 'lucide-react';

export default function GenerationMetrics({ metrics, memorySnapshot }) {
  return (
    <section className="card">
      <div className="card-header">
        <div className="card-header-left">
          <Gauge size={15} color="#1e3a8a" />
          <h3 className="card-title">B. Generation Metrics</h3>
        </div>
        {metrics?.stop_reason && (
          <span className="badge badge-neutral mono">{metrics.stop_reason}</span>
        )}
      </div>

      <div className="card-body">
        <div className="kv-grid" style={{ gridTemplateColumns: 'repeat(3, 1fr)', margin: 0 }}>
          <div className="kv-box">
            <div className="kv-label">Time to First Token</div>
            <div className="kv-val mono">{metrics ? `${metrics.ttft_ms} ms` : '—'}</div>
          </div>
          <div className="kv-box">
            <div className="kv-label">Total Time</div>
            <div className="kv-val mono">{metrics ? `${metrics.total_time_s} s` : '—'}</div>
          </div>
          <div className="kv-box">
            <div className="kv-label">Throughput</div>
            <div className="kv-val mono">{metrics ? `${metrics.tokens_per_second} tok/s` : '—'}</div>
          </div>
          <div className="kv-box">
            <div className="kv-label">Input Tokens</div>
            <div className="kv-val mono">{metrics ? metrics.input_token_count : '—'}</div>
          </div>
          <div className="kv-box">
            <div className="kv-label">Output Tokens</div>
            <div className="kv-val mono">{metrics ? metrics.output_token_count : '—'}</div>
          </div>
          <div className="kv-box">
            <div className="kv-label">Model RAM (RSS)</div>
            <div className="kv-val mono">
              {metrics?.process_rss_gb ?? memorySnapshot?.process_rss_gb ?? '—'} GB
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
