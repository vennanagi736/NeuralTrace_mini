import React, { useState, useEffect } from 'react';
import { Lightbulb, Play, Loader2, AlertCircle, Info } from 'lucide-react';

export default function ExplanationPanel({
  session,
  onRunPerturbation,
  perturbationResult,
  isPerturbing,
  perturbationError,
}) {
  const [editedPrompt, setEditedPrompt] = useState('');

  useEffect(() => {
    if (session?.prompt) {
      setEditedPrompt(session.prompt);
    }
  }, [session?.session_id]);

  const attr = session?.attribution;
  const userTokens = (attr?.tokens || []).filter((t) => t.is_user_token);
  const displayTokens = userTokens.length > 0 ? userTokens : attr?.tokens || [];

  return (
    <section className="card">
      <div className="card-header">
        <div className="card-header-left">
          <Lightbulb size={15} color="#1e3a8a" />
          <h3 className="card-title">E. Explanation & Attribution</h3>
        </div>
        {attr?.target_token && (
          <span className="badge badge-blue mono">
            Target: {JSON.stringify(attr.target_token)}
          </span>
        )}
      </div>

      <div className="card-body">
        {!session ? (
          <div style={{ color: 'var(--text-muted)', fontSize: 12.5, padding: '14px 0', textAlign: 'center' }}>
            Run inference to compute Gradient × Input embedding saliency and run controlled prompt perturbation tests.
          </div>
        ) : !attr || attr.error ? (
          <div className="notice-box notice-warning">
            <Info size={14} />
            <span>
              {attr?.error || 'Input attribution is unavailable for this runtime or session.'}
            </span>
          </div>
        ) : (
          <>
            <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--accent-navy)', marginBottom: 6 }}>
              {attr.method}
            </div>
            <div className="token-chip-list" style={{ marginBottom: 10 }}>
              {displayTokens.map((t) => {
                const intensity = Math.min(0.85, Math.max(0.05, t.relative_to_max));
                return (
                  <span
                    key={t.position}
                    className="token-chip mono"
                    style={{
                      backgroundColor: `rgba(37, 99, 235, ${intensity * 0.35})`,
                      borderColor: intensity > 0.45 ? '#2563eb' : '#cbd5e1',
                    }}
                    title={`Raw saliency: ${t.raw_saliency} | User share: ${(t.user_share * 100).toFixed(1)}%`}
                  >
                    <span>{t.token.replace(/\n/g, '↵') || '·'}</span>
                    <span style={{ fontSize: 10, color: 'var(--accent-navy)', fontWeight: 700 }}>
                      {(t.user_share * 100).toFixed(0)}%
                    </span>
                  </span>
                );
              })}
            </div>

            <div style={{ borderTop: '1px solid var(--border-subtle)', paddingTop: 10, marginTop: 8 }}>
              <div style={{ fontSize: 12, fontWeight: 700, color: 'var(--accent-navy)', marginBottom: 5 }}>
                Controlled Input Variation Test
              </div>
              <textarea
                className="chat-textarea"
                style={{ minHeight: 50, marginBottom: 6 }}
                value={editedPrompt}
                onChange={(e) => setEditedPrompt(e.target.value)}
                placeholder="Modify the prompt slightly to observe exact logit & probability shifts..."
              />
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                style={{ width: '100%' }}
                disabled={isPerturbing || !editedPrompt.trim()}
                onClick={() => onRunPerturbation(session.session_id, editedPrompt)}
              >
                {isPerturbing ? <Loader2 size={13} className="spin" /> : <Play size={13} />}
                <span>{isPerturbing ? 'Measuring Distribution Shift...' : 'Measure Prediction Shift'}</span>
              </button>

              {perturbationError && (
                <div className="notice-box notice-error" style={{ marginTop: 8 }}>
                  <AlertCircle size={13} />
                  <span>{perturbationError}</span>
                </div>
              )}

              {perturbationResult && (
                <div style={{ marginTop: 8, fontSize: 12 }}>
                  <div className="kv-grid" style={{ margin: '0 0 6px' }}>
                    <div className="kv-box">
                      <div className="kv-label">JS Divergence</div>
                      <div className="kv-val mono">{perturbationResult.js_divergence_bits} bits</div>
                    </div>
                    <div className="kv-box">
                      <div className="kv-label">TV Distance</div>
                      <div className="kv-val mono">
                        {(perturbationResult.total_variation_distance * 100).toFixed(1)}%
                      </div>
                    </div>
                  </div>
                  <div style={{ color: 'var(--text-secondary)', marginBottom: 6 }}>
                    Top-1 token:{' '}
                    <code>{JSON.stringify(perturbationResult.original_top_token.token)}</code> (
                    {(perturbationResult.original_top_token.probability * 100).toFixed(1)}%) →{' '}
                    <code>{JSON.stringify(perturbationResult.modified_top_token.token)}</code> (
                    {(perturbationResult.modified_top_token.probability * 100).toFixed(1)}%)
                  </div>
                </div>
              )}
            </div>

            <div className="notice-box notice-info" style={{ marginTop: 10 }}>
              <Info size={14} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <strong>Limitations:</strong>
                <ul style={{ margin: '3px 0 0 14px', padding: 0 }}>
                  {(attr.limitations || []).map((lim, i) => (
                    <li key={i}>{lim}</li>
                  ))}
                </ul>
              </div>
            </div>
          </>
        )}
      </div>
    </section>
  );
}
