import React, { useState } from 'react';
import { NeuralNetworkSvg } from '../components/NeuralNetworkVisualization';

const STAGES = {
  input: {
    title: '1. Input layer — question, words, and embeddings',
    color: 'var(--warm)',
    summary:
      'A language model operates on numeric vectors rather than raw characters. The tokenizer splits the question into subword tokens and looks up a dense vector for each token ID.',
    bullets: [
      'Original question: formatted with the model chat template.',
      'Tokenization: subwords are merged into whole words in the diagram; raw token pieces remain inspectable.',
      'Embedding lookup: maps each token ID to a hidden-size vector (e.g., 1,536 dimensions for Qwen2.5-1.5B).',
    ],
  },
  hidden: {
    title: '2. Hidden layer — transformer blocks (attention and MLP)',
    color: 'var(--hidden)',
    summary:
      'Embeddings pass sequentially through N transformer blocks. Each block updates token representations using self-attention (context across tokens) and a feed-forward MLP.',
    bullets: [
      'Self-attention: weighs which earlier tokens inform the current position.',
      'Feed-forward MLP: transforms features through nonlinear activations.',
      'Sampled dimensions: the diagram displays 5 of 1,536 dimensions from the selected block (chosen deterministically by highest |activation|).',
    ],
  },
  output: {
    title: '3. Output layer — answer candidates and conditioned reply',
    color: 'var(--accent)',
    summary:
      'In Answer-first mode (default), candidates are generated and scored first by average per-token log-probability under the prompt, the highest-scoring one is selected before any chat text exists, and then the reply is written conditioned on that selection. Probabilities are model likelihoods among the candidates shown, not verified facts.',
    bullets: [
      'Step 1 (Candidates): generates 4–5 short peer answers of the same entity type and normalizes variants.',
      'Step 2 (Batched scoring & selection): scores every candidate in one batched pass reusing the cached prompt KV state, selects the winner (Most likely argmax by default, or Sample), and highlights it before replying.',
      'Step 3 (Reply & verify): streams the reply conditioned on the selected answer and verifies that the reply names it (or switches cleanly in Natural mode where the model answers freely first).',
    ],
  },
};

export default function HowItWorks({
  architecture,
  session,
  entityState,
  selectedLayer,
  onSelectLayer,
  activeStage,
  isGenerating,
}) {
  const [focusedStage, setFocusedStage] = useState('input');

  const layerSummaries = session?.layer_summaries || [];
  const currentLayerSummary =
    layerSummaries.find((l) => l.layer_index === selectedLayer) || layerSummaries[0];
  const numLayers =
    architecture?.num_hidden_layers ||
    (layerSummaries.length ? layerSummaries.length - 1 : 28);

  const stageInfo = STAGES[focusedStage];
  const lastStep =
    session?.generation_steps?.length > 0
      ? session.generation_steps[session.generation_steps.length - 1]
      : null;

  return (
    <div className="page-stack">
      <section className="panel">
        <div className="panel-header">
          <h1 className="panel-title">How NeuralTrace works</h1>
          <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
            Pipeline guide
          </span>
        </div>
        <div className="panel-body">
          <p style={{ margin: '0 0 12px', fontSize: 14, color: 'var(--ink-soft)' }}>
            Language models produce answers one token at a time through three stages: the{' '}
            <strong style={{ color: 'var(--ink)' }}>Input layer</strong> (tokenization and
            embeddings), the <strong style={{ color: 'var(--ink)' }}>Hidden layer</strong>{' '}
            (stacked transformer blocks), and the{' '}
            <strong style={{ color: 'var(--ink)' }}>Output layer</strong> (next-token prediction
            and candidate scoring). Select a stage below or click any column in the diagram.
          </p>

          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              flexWrap: 'wrap',
              gap: 10,
              paddingTop: 10,
              borderTop: '1px solid var(--rule)',
              fontSize: 13,
            }}
          >
            <span style={{ color: 'var(--ink-soft)' }}>Question</span>
            <span style={{ color: 'var(--rule)' }}>→</span>
            <button
              type="button"
              className={`btn btn-sm ${focusedStage === 'input' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFocusedStage('input')}
            >
              1. Input layer
            </button>
            <span style={{ color: 'var(--rule)' }}>→</span>
            <button
              type="button"
              className={`btn btn-sm ${focusedStage === 'hidden' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFocusedStage('hidden')}
            >
              2. Hidden layer
            </button>
            <span style={{ color: 'var(--rule)' }}>→</span>
            <button
              type="button"
              className={`btn btn-sm ${focusedStage === 'output' ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setFocusedStage('output')}
            >
              3. Output layer
            </button>
            <span style={{ color: 'var(--rule)' }}>→</span>
            <span style={{ color: 'var(--ink)' }}>Selected answer</span>
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Interactive pipeline diagram</h2>
          <select
            className="select-input"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12.5 }}
            value={selectedLayer}
            onChange={(e) => onSelectLayer(parseInt(e.target.value, 10))}
            aria-label="Select transformer block"
          >
            <option value={0}>Embedding (L0)</option>
            {Array.from({ length: numLayers }, (_, i) => i + 1).map((idx) => (
              <option key={idx} value={idx}>
                Block {idx} of {numLayers}
              </option>
            ))}
          </select>
        </div>
        <div className="panel-body">
          <NeuralNetworkSvg
            architecture={architecture}
            session={session}
            currentLayerSummary={currentLayerSummary}
            entityState={entityState}
            activeStage={activeStage || focusedStage}
            isGenerating={isGenerating}
            selectedLayer={selectedLayer}
            expanded={true}
            onSelectStage={(stage) => setFocusedStage(stage)}
          />

          <div
            style={{
              marginTop: 14,
              padding: 14,
              borderRadius: 'var(--radius)',
              background: 'var(--paper)',
              border: '1px solid var(--rule)',
              borderLeft: `3px solid ${stageInfo.color}`,
            }}
          >
            <h3 style={{ margin: '0 0 6px', fontSize: 15, color: 'var(--ink)' }}>
              {stageInfo.title}
            </h3>
            <p style={{ margin: '0 0 8px', fontSize: 13.5, color: 'var(--ink-soft)' }}>
              {stageInfo.summary}
            </p>
            <ul style={{ margin: '0 0 10px', paddingLeft: 18, fontSize: 13, color: 'var(--ink)' }}>
              {stageInfo.bullets.map((b, i) => (
                <li key={i} style={{ marginBottom: 4 }}>
                  {b}
                </li>
              ))}
            </ul>

            {session?.prompt ? (
              <div
                style={{
                  background: 'var(--surface)',
                  border: '1px solid var(--rule)',
                  borderRadius: 'var(--radius)',
                  padding: '8px 12px',
                  fontSize: 12.5,
                }}
              >
                <strong>Current session: </strong>
                {focusedStage === 'input' && (
                  <span>
                    &ldquo;{session.prompt}&rdquo; ·{' '}
                    <span className="mono">{session.input_token_ids?.length || 0}</span> tokens,
                    embedding shape{' '}
                    <span className="mono">
                      [{session.embedding_info?.embedding_shape?.join('×') || '—'}]
                    </span>
                    .
                  </span>
                )}
                {focusedStage === 'hidden' && (
                  <span>
                    {selectedLayer === 0 ? 'Embedding (L0)' : `Block ${selectedLayer}`}
                    {currentLayerSummary
                      ? ` · mean=${currentLayerSummary.mean}, std=${currentLayerSummary.std}, L2=${currentLayerSummary.l2_norm}.`
                      : ' — hidden-state statistics unavailable.'}
                  </span>
                )}
                {focusedStage === 'output' && (
                  <span>
                    {entityState?.selected
                      ? `Selected answer: ${entityState.selected}. `
                      : ''}
                    Generated <span className="mono">{session.output_token_ids?.length || 0}</span>{' '}
                    tokens.
                    {lastStep
                      ? ` Last token ${JSON.stringify(lastStep.selected_token)} (p=${(
                          lastStep.selected_probability * 100
                        ).toFixed(1)}%).`
                      : ''}
                  </span>
                )}
              </div>
            ) : (
              <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                Send a question on the Dashboard to inspect live model data here.
              </div>
            )}
          </div>
        </div>
      </section>

      <section className="panel">
        <div className="panel-header">
          <h2 className="panel-title">Autoregressive generation and synchronization</h2>
        </div>
        <div className="panel-body">
          <div className="page-grid-2">
            <div>
              <h3 style={{ margin: '0 0 6px', fontSize: 14 }}>Token-by-token decoding</h3>
              <ol style={{ margin: 0, paddingLeft: 18, fontSize: 13.5, color: 'var(--ink-soft)' }}>
                <li style={{ marginBottom: 4 }}>
                  <strong style={{ color: 'var(--ink)' }}>Prefill:</strong> prompt tokens run
                  through all transformer blocks once, caching key/value attention states.
                </li>
                <li style={{ marginBottom: 4 }}>
                  <strong style={{ color: 'var(--ink)' }}>Next-token logits:</strong> the LM head
                  scores the full vocabulary at each step; softmax turns logits into probabilities.
                </li>
                <li style={{ marginBottom: 4 }}>
                  <strong style={{ color: 'var(--ink)' }}>Sampling:</strong> temperature, top-K,
                  and top-P pick the next token until EOS or max tokens.
                </li>
                <li>
                  <strong style={{ color: 'var(--ink)' }}>Answer-first vs. Natural mode:</strong>{' '}
                  in Answer-first mode, candidates are scored first, the highest-scoring one is
                  selected, then the reply is written conditioned on that selection. In Natural
                  mode, the model answers freely and the trace extracts and scores candidates
                  afterwards. Probabilities always reflect model likelihoods, not verified facts.
                </li>
              </ol>
            </div>
            <div>
              <h3 style={{ margin: '0 0 6px', fontSize: 14 }}>Single inference session</h3>
              <p style={{ margin: 0, fontSize: 13.5, color: 'var(--ink-soft)' }}>
                The conversation panel, Trace diagram, Neural Network Explorer, and Why This
                Answer? page all read from the same backend inference session. Hidden-state
                statistics and token probabilities come directly from PyTorch tensors during real
                model execution.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
