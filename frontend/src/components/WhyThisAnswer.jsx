import React, { useMemo } from 'react';
import { CheckCircle2, FileText, ShieldAlert, Sparkles } from 'lucide-react';

function extractExplanationPoints(responseText) {
  if (!responseText || !responseText.trim()) return [];
  // Split bullet lines or sentences cleanly into concise, readable points
  const rawLines = responseText
    .split(/\n+/)
    .map((l) => l.replace(/^[-*•\d.)]+\s*/, '').trim())
    .filter((l) => l.length > 8);

  if (rawLines.length >= 2) {
    return rawLines.slice(0, 5);
  }

  const sentences = responseText
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 8);

  return sentences.slice(0, 5);
}

export default function WhyThisAnswer({ session, isExampleMode }) {
  const explanationPoints = useMemo(
    () => extractExplanationPoints(session?.response),
    [session?.response]
  );

  const topFactors = session?.attribution?.top_influential_tokens || [];
  const steps = session?.generation_steps || [];

  const avgProbPct = useMemo(() => {
    if (!steps.length) return null;
    const sum = steps.reduce((acc, s) => acc + (s.selected_probability || 0), 0);
    return ((sum / steps.length) * 100).toFixed(1);
  }, [steps]);

  const avgEntropy = useMemo(() => {
    if (!steps.length) return null;
    const sum = steps.reduce((acc, s) => acc + (s.entropy || 0), 0);
    return (sum / steps.length).toFixed(2);
  }, [steps]);

  return (
    <section className="card card-why-answer" aria-label="Why This Answer">
      <div className="card-header">
        <div className="card-header-left">
          <CheckCircle2 size={15} color="#13a89e" />
          <h3 className="card-title">Why This Answer?</h3>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {isExampleMode && <span className="badge badge-orange">ILLUSTRATIVE EXAMPLE</span>}
          <span className="badge badge-teal">Evidence &amp; Factors</span>
        </div>
      </div>

      <div className="card-body">
        {!session || !session.response ? (
          <div style={{ color: 'var(--text-muted)', fontSize: 12.5, padding: '10px 0' }}>
            Send a question in the center chatbot to view key prompt factors influencing the
            prediction, structured reasons from the generated answer, and explicit source status.
          </div>
        ) : (
          <div>
            {/* 1. Key Prompt Factors (Observable Ablation Evidence) */}
            <div className="why-section-block">
              <div className="why-heading">
                <Sparkles size={13} color="#15803d" />
                <span>Important Input Factors (Observable Sensitivity)</span>
              </div>
              {topFactors.length > 0 ? (
                <div className="token-chip-list">
                  {topFactors.slice(0, 6).map((t) => (
                    <span
                      key={t.position}
                      className="token-chip mono"
                      style={{
                        background: '#f2fbf8',
                        borderColor: '#99f6e4',
                        color: '#0f766e',
                      }}
                      title={`Leave-one-out |ΔLogit| = ${t.raw_saliency}`}
                    >
                      <span>{t.token.trim() || t.token}</span>
                      <strong>{(t.user_share * 100).toFixed(0)}%</strong>
                    </span>
                  ))}
                </div>
              ) : (
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  Input token attribution is unavailable for this session.
                </div>
              )}
            </div>

            {/* 2. Main Reasons Supporting the Generated Answer */}
            <div className="why-section-block">
              <div className="why-heading">
                <FileText size={13} color="#15803d" />
                <span>Generated Explanation Points (Model Output — Unverified)</span>
              </div>
              {explanationPoints.length > 0 ? (
                <ul className="why-point-list">
                  {explanationPoints.map((pt, idx) => (
                    <li key={idx}>{pt}</li>
                  ))}
                </ul>
              ) : (
                <p style={{ margin: 0, fontSize: 12.5, color: 'var(--text-secondary)' }}>
                  {session.response}
                </p>
              )}
            </div>

            {/* 3. Prediction Certainty & Retrieved Evidence Distinction */}
            <div className="why-section-block">
              <div className="why-heading">
                <ShieldAlert size={13} color="#13a89e" />
                <span>Retrieved Sources vs. Model Confidence</span>
              </div>
              <div style={{ fontSize: 12, color: 'var(--text-secondary)', marginBottom: 6 }}>
                <strong>Retrieved External Sources:</strong> None — generated offline from
                parametric weights of{' '}
                <code className="mono">{session.model_id}</code> without web or database retrieval.
              </div>
              {avgProbPct !== null && (
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 6 }}>
                  <span className="badge badge-teal mono">
                    Mean Step Prob: {avgProbPct}%
                  </span>
                  <span className="badge badge-green mono">
                    Mean Entropy: {avgEntropy} bits
                  </span>
                  {session.metrics && (
                    <span className="badge badge-neutral mono">
                      {session.metrics.output_token_count} tok in {session.metrics.total_time_s}s
                    </span>
                  )}
                </div>
              )}
              <div style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                Note: Input sensitivity and token probabilities explain how the model selected
                tokens, not whether factual claims are externally verified.
              </div>
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
