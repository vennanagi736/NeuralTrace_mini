import React from 'react';
import { Loader2, RefreshCw } from 'lucide-react';

export default function WhyThisAnswerPage({
  session,
  whyAnswerData,
  isWhyLoading,
  whyError,
  onRefreshWhyAnswer,
}) {
  if (!session || !session.response) {
    return (
      <div className="page-stack">
        <section className="panel">
          <div className="panel-header">
            <h1 className="panel-title">Why this answer?</h1>
          </div>
          <div className="panel-body">
            <p style={{ margin: 0, fontSize: 14, color: 'var(--ink-soft)' }}>
              Ask a question in the Dashboard conversation panel first. In Answer-first mode,
              candidates are scored first, the highest-scoring one is selected, then the reply is
              written. This page separates (A) what the language model generated, (B) how the
              candidates were scored and selected, and (C) an evidence-based comparison against
              peer alternatives using retrieved factual sources.
            </p>
          </div>
        </section>
      </div>
    );
  }

  const gen = whyAnswerData?.model_generation;
  const ent = whyAnswerData?.entity_identification;
  const comp = whyAnswerData?.evidence_comparison;
  const limitations = whyAnswerData?.limitations || [];

  return (
    <div className="page-stack">
      <section className="panel">
        <div className="panel-header">
          <h1 className="panel-title">
            Why this answer? — generation, identification, and factual evidence
          </h1>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            disabled={isWhyLoading}
            onClick={onRefreshWhyAnswer}
          >
            {isWhyLoading ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
            <span>{isWhyLoading ? 'Retrieving evidence…' : 'Refresh evidence'}</span>
          </button>
        </div>
        <div className="panel-body">
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 16, alignItems: 'baseline', justifyContent: 'space-between' }}>
            <div>
              <div style={{ fontSize: 12, color: 'var(--ink-soft)' }}>Question</div>
              <div style={{ fontSize: 15, fontWeight: 600, color: 'var(--ink)' }}>
                {session.prompt}
              </div>
            </div>

            {ent?.selected_entity && (
              <div style={{ borderLeft: '3px solid var(--accent)', paddingLeft: 12 }}>
                <div style={{ fontSize: 12, color: 'var(--ink-soft)' }}>Selected entity</div>
                <div style={{ fontSize: 16, fontWeight: 600, color: 'var(--accent)' }}>
                  {ent.selected_entity}
                </div>
              </div>
            )}
          </div>

          {whyError && (
            <div className="notice-box notice-warn" style={{ marginTop: 12 }}>
              <span>Could not load comparison analysis: {whyError}</span>
            </div>
          )}
        </div>
      </section>

      {isWhyLoading && !whyAnswerData ? (
        <section className="panel">
          <div className="panel-body" style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <Loader2 size={16} className="spin" color="var(--accent)" />
            <span style={{ fontSize: 13.5, color: 'var(--ink-soft)' }}>
              Retrieving factual evidence for comparison…
            </span>
          </div>
        </section>
      ) : (
        <>
          <div className="page-grid-2">
            {/* A. MODEL GENERATION */}
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">A. Model generation</h2>
                <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
                  {gen?.model_id || session.model_id}
                </span>
              </div>
              <div className="panel-body">
                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 4 }}>
                  Generated answer
                </div>
                <div
                  style={{
                    borderLeft: '2px solid var(--rule)',
                    padding: '4px 0 4px 12px',
                    fontSize: 13.5,
                    color: 'var(--ink)',
                    marginBottom: 12,
                    whiteSpace: 'pre-wrap',
                  }}
                >
                  {gen?.response || session.response}
                </div>

                <div style={{ fontSize: 12.5, color: 'var(--ink-soft)', marginBottom: 6 }}>
                  Generated tokens ({gen?.output_token_count ?? session.output_token_ids?.length ?? 0})
                </div>
                <div className="token-chip-list" style={{ maxHeight: 96, overflowY: 'auto', marginBottom: 12 }}>
                  {(gen?.step_samples?.length
                    ? gen.step_samples
                    : (session.output_tokens || []).map((t, i) => ({ step: i, token: t }))
                  ).map((s, idx) => (
                    <span
                      key={idx}
                      className="token-chip mono"
                      title={
                        s.probability !== undefined
                          ? `Step ${s.step + 1} | p=${(s.probability * 100).toFixed(1)}% | logit=${s.logit}`
                          : `Token ${idx + 1}`
                      }
                    >
                      <span>{(s.token || '').replace(/\n/g, '↵') || '·'}</span>
                      {s.probability !== undefined && (
                        <span style={{ color: 'var(--accent)', fontSize: 11 }}>
                          {(s.probability * 100).toFixed(0)}%
                        </span>
                      )}
                    </span>
                  ))}
                </div>

                <div className="notice-box">
                  <span>
                    {gen?.note ||
                      'Next-token probabilities measure token continuation likelihood, not verified factual truth.'}
                  </span>
                </div>
              </div>
            </section>

            {/* B. ENTITY IDENTIFICATION & CANDIDATE SCORING */}
            <section className="panel">
              <div className="panel-header">
                <h2 className="panel-title">B. Candidate selection and scoring</h2>
                <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
                  {ent?.selected_before_reply
                    ? 'Answer-first (selected before reply)'
                    : ent?.grounded_in_response
                    ? 'Natural (grounded in answer)'
                    : 'Post-generation'}
                </span>
              </div>
              <div className="panel-body">
                <table className="data-table" style={{ marginBottom: 12 }}>
                  <tbody>
                    <tr>
                      <th>Selected entity</th>
                      <td className="mono" style={{ fontWeight: 600, color: 'var(--accent)' }}>
                        {ent?.selected_entity || 'None identified'}
                      </td>
                    </tr>
                    <tr>
                      <th>Method / mode</th>
                      <td className="mono" style={{ fontSize: 12 }}>
                        {ent?.extraction_method || '—'}
                        {ent?.verification_status ? ` · verify: ${ent.verification_status}` : ''}
                      </td>
                    </tr>
                    {(typeof ent?.timings_ms?.send_to_selected_ms === 'number' ||
                      typeof ent?.timings_ms?.send_to_first_token_ms === 'number') && (
                      <tr>
                        <th>Stage timings</th>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {typeof ent?.timings_ms?.send_to_selected_ms === 'number'
                            ? `Send→selected: ${(ent.timings_ms.send_to_selected_ms / 1000).toFixed(2)}s`
                            : ''}
                          {typeof ent?.timings_ms?.send_to_first_token_ms === 'number'
                            ? ` · Send→first token: ${(ent.timings_ms.send_to_first_token_ms / 1000).toFixed(2)}s`
                            : ''}
                        </td>
                      </tr>
                    )}
                    <tr>
                      <th>Scored answer candidates</th>
                      <td>
                        {ent?.candidates?.length ? (
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                            {ent.candidates.map((c) => (
                              <span
                                key={c.name}
                                className={`token-chip mono ${c.selected ? 'selected' : ''}`}
                                title={`Mean log-prob/tok: ${c.mean_logprob ?? c.score_logprob}${
                                  c.sum_logprob !== undefined && c.sum_logprob !== null
                                    ? ` · Sum: ${c.sum_logprob} (${c.token_count ?? '?'} tok)`
                                    : ''
                                }`}
                              >
                                {c.name}: {(c.prob * 100).toFixed(1)}%
                                {c.selected ? ' (Selected)' : ''}
                              </span>
                            ))}
                          </div>
                        ) : ent?.alternatives?.length ? (
                          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
                            {ent.alternatives.map((a) => (
                              <span key={a} className="token-chip">
                                {a}
                              </span>
                            ))}
                          </div>
                        ) : (
                          'No discrete peer candidates'
                        )}
                      </td>
                    </tr>
                  </tbody>
                </table>

                <div className="notice-box notice-accent">
                  <span>
                    {ent?.note ||
                      'Candidates are scored by average per-token log-probability under the prompt; probabilities reflect model likelihoods among listed candidates, not verified facts.'}
                  </span>
                </div>
              </div>
            </section>
          </div>

          {/* C. EVIDENCE-BASED COMPARISON */}
          <section className="panel">
            <div className="panel-header">
              <h2 className="panel-title">
                C. Evidence-based comparison ({ent?.selected_entity || 'selected entity'} vs. peers)
              </h2>
              <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
                {comp?.retrieval_status === 'retrieved'
                  ? 'Sources retrieved'
                  : comp?.retrieval_status === 'partial'
                  ? 'Partial evidence'
                  : 'External retrieval unavailable'}
              </span>
            </div>

            <div className="panel-body">
              {!ent?.selected_entity ? (
                <div className="notice-box notice-warn">
                  <span>
                    No distinct entity was extracted from this response, so a multi-entity factual
                    comparison table does not apply.
                  </span>
                </div>
              ) : (
                <>
                  {comp?.sources?.length > 0 && (
                    <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginBottom: 12, fontSize: 12.5 }}>
                      {comp.sources.map((src) => (
                        <span key={src.entity} className="token-chip">
                          <strong>{src.entity}:</strong>
                          {src.source_url ? (
                            <a
                              href={src.source_url}
                              target="_blank"
                              rel="noreferrer"
                              className="link-plain"
                            >
                              {src.source_name}
                            </a>
                          ) : (
                            <span style={{ color: 'var(--ink-soft)' }}>Source unavailable</span>
                          )}
                        </span>
                      ))}
                    </div>
                  )}

                  <div style={{ overflowX: 'auto' }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th style={{ width: 155 }}>Factor</th>
                          <th style={{ width: 205 }}>Relevance to question</th>
                          <th>{ent.selected_entity} (Selected) — evidence and source</th>
                          <th>Alternatives — evidence</th>
                          <th style={{ width: 130 }}>Status</th>
                        </tr>
                      </thead>
                      <tbody>
                        {(comp?.factors || []).map((row) => {
                          const supported = row.support_status === 'supported';
                          return (
                            <tr key={row.factor} className={supported ? 'why-evidence-supported' : ''}>
                              <td style={{ fontWeight: 600, verticalAlign: 'top' }}>
                                {row.factor}
                              </td>
                              <td style={{ color: 'var(--ink-soft)', verticalAlign: 'top' }}>
                                {row.relation_to_question}
                              </td>
                              <td style={{ verticalAlign: 'top' }}>
                                <div style={{ marginBottom: 4 }}>
                                  {row.selected_evidence}
                                </div>
                                <div style={{ fontSize: 11.5, color: 'var(--ink-soft)' }}>
                                  Source:{' '}
                                  {row.selected_source_url ? (
                                    <a
                                      href={row.selected_source_url}
                                      target="_blank"
                                      rel="noreferrer"
                                      className="link-plain"
                                    >
                                      {row.selected_source}
                                    </a>
                                  ) : (
                                    row.selected_source
                                  )}
                                </div>
                              </td>
                              <td style={{ verticalAlign: 'top' }}>
                                {row.alternative_evidence?.length ? (
                                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                                    {row.alternative_evidence.map((alt) => (
                                      <div
                                        key={alt.entity}
                                        style={{
                                          paddingBottom: 5,
                                          borderBottom: '1px dashed var(--rule)',
                                        }}
                                      >
                                        <strong>{alt.entity}:</strong>{' '}
                                        <span style={{ color: 'var(--ink-soft)' }}>
                                          {alt.evidence}
                                        </span>
                                        {alt.source_url && (
                                          <div style={{ fontSize: 11, color: 'var(--ink-soft)' }}>
                                            Source:{' '}
                                            <a href={alt.source_url} target="_blank" rel="noreferrer" className="link-plain">
                                              {alt.source}
                                            </a>
                                          </div>
                                        )}
                                      </div>
                                    ))}
                                  </div>
                                ) : (
                                  <span style={{ color: 'var(--ink-soft)' }}>No peer entities compared.</span>
                                )}
                              </td>
                              <td style={{ verticalAlign: 'top', fontWeight: 500, color: supported ? 'var(--accent)' : 'var(--ink-soft)' }}>
                                {supported ? 'Evidence found' : 'Evidence unavailable'}
                              </td>
                            </tr>
                          );
                        })}
                      </tbody>
                    </table>
                  </div>
                </>
              )}
            </div>
          </section>

          <div className="notice-box">
            <div>
              <strong>Limitations and missing evidence:</strong>
              <ul style={{ margin: '4px 0 0', paddingLeft: 18 }}>
                {limitations.map((item, idx) => (
                  <li key={idx} style={{ marginBottom: 3 }}>
                    {item}
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
