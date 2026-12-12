import React, { useState, useMemo, useEffect, useRef } from 'react';
import {
  ChevronLeft,
  ChevronRight,
  ChevronDown,
  ChevronUp,
  Loader2,
  RotateCcw,
} from 'lucide-react';
import { buildStagedOutputSlots } from '../utils/entityStageState';

function clamp01(v) {
  return Math.max(0, Math.min(1, v));
}

function truncateLabel(text, maxLen = 22) {
  const clean = (text || '').replace(/\s+/g, ' ').trim();
  if (!clean) return '·';
  return clean.length > maxLen ? `${clean.slice(0, maxLen - 1)}…` : clean;
}

function trimEdge(x1, y1, r1, x2, y2, r2) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  const dist = Math.hypot(dx, dy) || 1;
  const ux = dx / dist;
  const uy = dy / dist;
  return {
    sx: x1 + ux * (r1 + 1.5),
    sy: y1 + uy * (r1 + 1.5),
    tx: x2 - ux * (r2 + 4.5),
    ty: y2 - uy * (r2 + 4.5),
  };
}

const CLIENT_STOPWORDS = new Set([
  'the', 'a', 'an', 'it', 'its', 'some', 'one', 'this', 'that', 'these', 'those',
  'what', 'which', 'who', 'where', 'when', 'why', 'how', 'is', 'are', 'was', 'were',
  'of', 'in', 'on', 'at', 'to', 'for', 'with', 'by', 'from', 'and', 'or',
]);

export function mergeTokensClient(tokens = [], userSpan = null, maxWords = 6) {
  let slice = tokens;
  if (Array.isArray(userSpan) && userSpan.length === 2 && userSpan[1] > userSpan[0]) {
    const s = tokens.slice(userSpan[0], userSpan[1]);
    if (s.length) slice = s;
  }

  const merged = [];
  let curText = '';
  let curRaw = [];

  const flush = () => {
    const cleaned = curText.trim().replace(/^[^\w]+|[^\w]+$/g, '');
    if (cleaned) {
      merged.push({ text: cleaned, tokens: [...curRaw] });
    }
    curText = '';
    curRaw = [];
  };

  for (const tok of slice) {
    if (!tok || (tok.startsWith('<|') && tok.endsWith('|>')) || tok === '<think>') {
      flush();
      continue;
    }
    const norm = tok.replace(/[▁Ġ]/g, ' ');
    const startsNew = /^\s/.test(norm);
    const stripped = norm.trim();
    if (!stripped || /^[^\w\s]+$/.test(stripped)) {
      flush();
      continue;
    }
    if (startsNew && curRaw.length > 0) {
      flush();
    }
    curText += stripped;
    curRaw.push(tok);
  }
  flush();

  if (merged.length <= maxWords) {
    return { words: merged, extraCount: 0 };
  }
  const meaningful = merged.filter((w) => !CLIENT_STOPWORDS.has(w.text.toLowerCase()));
  const pool = meaningful.length >= 3 ? meaningful : merged;
  const shown = pool.slice(0, maxWords);
  return { words: shown, extraCount: Math.max(0, merged.length - shown.length) };
}

export function NeuralNetworkSvg({
  architecture,
  session,
  currentLayerSummary,
  entityState,
  activeStage,
  isGenerating,
  selectedLayer,
  expanded = false,
  onSelectStage,
}) {
  const containerRef = useRef(null);
  const [svgWidth, setSvgWidth] = useState(720);
  const [focusedNode, setFocusedNode] = useState(null);
  const [showModeTooltip, setShowModeTooltip] = useState(false);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || typeof ResizeObserver === 'undefined') return undefined;
    const updateSize = () => {
      const w = el.clientWidth;
      if (w > 0) {
        setSvgWidth(Math.max(580, Math.min(920, Math.round(w))));
      }
    };
    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const svgHeight = expanded ? 390 : 340;
  const topOffset = 42;
  const innerHeight = svgHeight - topOffset - 22;

  const inputX = Math.round(svgWidth * 0.21);
  const hiddenX = Math.round(svgWidth * 0.455);
  const outputX = Math.round(svgWidth * 0.655);

  const hiddenContract = entityState?.hidden;
  const dimTotal =
    hiddenContract?.dim ||
    architecture?.hidden_size ||
    (currentLayerSummary?.shape ? currentLayerSummary.shape[currentLayerSummary.shape.length - 1] : 1536);

  const numLayers =
    hiddenContract?.blocks_total ||
    architecture?.num_hidden_layers ||
    (session?.layer_summaries?.length ? session.layer_summaries.length - 1 : 28);

  // 1. INPUT COLUMN NODES (merged whole words, up to 6 + "+N more")
  const { inputNodes, inputExtraCount } = useMemo(() => {
    let words = [];
    let extra = 0;

    if (entityState?.inputWords?.length > 0) {
      words = entityState.inputWords.slice(0, 6);
      extra = entityState.inputWordsExtraCount || 0;
    } else if (session?.input_tokens?.length > 0) {
      const merged = mergeTokensClient(session.input_tokens, session.user_token_span, 6);
      words = merged.words;
      extra = merged.extraCount;
    } else {
      words = [1, 2, 3, 4].map((n) => ({ text: `Input ${n}`, tokens: [] }));
    }

    const count = words.length;
    const gap = innerHeight / (count + 1);
    const nodes = words.map((w, idx) => ({
      id: `in-${idx}`,
      label: truncateLabel(w.text, 14),
      fullLabel: w.tokens?.length
        ? `Input word "${w.text}" — raw tokens: [${w.tokens.map((t) => JSON.stringify(t)).join(', ')}]`
        : `Input node "${w.text}"`,
      x: inputX,
      y: topOffset + gap * (idx + 1),
      r: 11,
      stage: 'input',
    }));
    return { inputNodes: nodes, inputExtraCount: extra };
  }, [entityState?.inputWords, entityState?.inputWordsExtraCount, session?.input_tokens, session?.user_token_span, inputX, innerHeight]);

  // 2. HIDDEN COLUMN NODES (5 deterministic top-|activation| dimensions from selected block)
  const hiddenNodes = useMemo(() => {
    const count = 5;
    const gap = innerHeight / (count + 1);

    let sampledDims = [];
    if (hiddenContract && hiddenContract.block === selectedLayer && hiddenContract.sampled?.length) {
      sampledDims = hiddenContract.sampled.slice(0, count);
    } else if (currentLayerSummary?.top_dims?.length) {
      sampledDims = currentLayerSummary.top_dims.slice(0, count);
    } else if (currentLayerSummary?.sample_values?.length) {
      const vals = currentLayerSummary.sample_values;
      const stride = Math.max(1, Math.floor(dimTotal / vals.length));
      sampledDims = vals
        .map((v, i) => ({ index: i * stride, value: v }))
        .sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
        .slice(0, count);
    }

    const maxAbs = sampledDims.length
      ? Math.max(0.001, ...sampledDims.map((d) => Math.abs(d.value)))
      : 1;

    return Array.from({ length: count }, (_, idx) => {
      const item = sampledDims[idx] || null;
      const norm = item ? clamp01(Math.abs(item.value) / maxAbs) : 0.4;
      return {
        id: `hid-${idx}`,
        x: hiddenX,
        y: topOffset + gap * (idx + 1),
        r: 13 + norm * 3,
        norm,
        dimIndex: item ? item.index : null,
        val: item ? item.value : null,
        stage: 'hidden',
        fullLabel: item
          ? `Block ${selectedLayer} of ${numLayers} · Dim #${item.index}: activation = ${
              item.value >= 0 ? '+' : ''
            }${item.value}`
          : `Hidden block ${selectedLayer} neuron ${idx + 1}`,
      };
    });
  }, [hiddenContract, currentLayerSummary, selectedLayer, numLayers, dimTotal, hiddenX, innerHeight]);

  // 3. STAGED OUTPUT COLUMN NODES (Stage 0 -> 1 -> 2 -> 3)
  const { outputMode, outputNodes } = useMemo(() => {
    const built = buildStagedOutputSlots(entityState);
    if (built.mode === 'no_entity') {
      return { outputMode: 'no_entity', outputNodes: [] };
    }
    const items =
      built.slots.length > 0
        ? built.slots
        : [1, 2, 3, 4, 5].map((n, idx) => ({
            id: `idle-${idx}`,
            label: `Candidate ${n}`,
            isSelected: false,
            prob: null,
            scoreLogprob: null,
            placeholder: true,
          }));

    const count = items.length;
    const gap = innerHeight / (count + 1);
    const nodes = items.map((item, idx) => ({
      ...item,
      x: outputX,
      y: topOffset + gap * (idx + 1),
      r: item.isSelected ? 14 : 11,
      stage: 'output',
        fullLabel: item.placeholder
        ? item.label
        : `${item.label}${
            item.prob !== null
              ? `: ${(item.prob * 100).toFixed(1)}% (mean log-prob ${
                  item.meanLogprob ?? item.scoreLogprob
                }${item.sumLogprob !== undefined && item.sumLogprob !== null ? `, sum ${item.sumLogprob}` : ''})`
              : ''
          }${item.isSelected ? ' — Selected' : ''}`,
    }));
    return { outputMode: built.mode, outputNodes: nodes };
  }, [entityState, outputX, innerHeight]);

  // 4. CONNECTIONS (Input->Hidden 1px hairline, Hidden->Output derived from real candidate prob)
  const { inputToHiddenEdges, hiddenInternalLinks, hiddenToOutputNeutral, hiddenToOutputSelected } =
    useMemo(() => {
      const in2hid = [];
      inputNodes.forEach((src, iIdx) => {
        hiddenNodes.forEach((dst, hIdx) => {
          if ((iIdx + hIdx) % 2 === 0 || Math.abs(iIdx - hIdx) <= 1) {
            const pts = trimEdge(src.x, src.y, src.r, dst.x, dst.y, dst.r);
            in2hid.push({
              id: `${src.id}->${dst.id}`,
              ...pts,
            });
          }
        });
      });

      const hidLinks = [];
      for (let i = 0; i < hiddenNodes.length - 1; i++) {
        const a = hiddenNodes[i];
        const b = hiddenNodes[i + 1];
        hidLinks.push({
          id: `hid-link-${i}`,
          x1: a.x,
          y1: a.y + a.r,
          x2: b.x,
          y2: b.y - b.r,
        });
      }

      const neutralOut = [];
      const selectedOut = [];
      outputNodes.forEach((out) => {
        hiddenNodes.forEach((hid) => {
          const pts = trimEdge(hid.x, hid.y, hid.r, out.x, out.y, out.r);
          if (out.isSelected) {
            const p = out.prob !== null ? clamp01(out.prob) : 0.45;
            selectedOut.push({
              id: `${hid.id}->${out.id}`,
              ...pts,
              width: 1.5 + p * 2.0,
              opacity: 0.72 + p * 0.25,
            });
          } else if (out.placeholder) {
            neutralOut.push({
              id: `${hid.id}->${out.id}`,
              ...pts,
              width: 1.0,
              opacity: 0.28,
            });
          } else {
            const p = out.prob !== null ? clamp01(out.prob) : 0.15;
            neutralOut.push({
              id: `${hid.id}->${out.id}`,
              ...pts,
              width: 1.0 + p * 1.4,
              opacity: 0.32 + p * 0.35,
            });
          }
        });
      });

      return {
        inputToHiddenEdges: in2hid,
        hiddenInternalLinks: hidLinks,
        hiddenToOutputNeutral: neutralOut,
        hiddenToOutputSelected: selectedOut,
      };
    }, [inputNodes, hiddenNodes, outputNodes]);

  const l2Display =
    hiddenContract && hiddenContract.block === selectedLayer
      ? hiddenContract.l2
      : currentLayerSummary?.l2_norm;

  const isScoringDone =
    entityState?.status === 'done' && entityState?.provenance?.candidate_scores === 'verified';

  const divider1X = Math.round((inputX + hiddenX) / 2);
  const divider2X = Math.round((hiddenX + outputX) / 2);
  const traceMode = entityState?.traceMode || session?.trace_mode || 'answer_first';
  const isAnswerFirst = traceMode === 'answer_first';
  const outputTextRightX = isAnswerFirst
    ? Math.min(svgWidth - 26, Math.max(hiddenX + 275, outputX + 140))
    : Math.min(svgWidth - 10, Math.max(hiddenX + 275, outputX + 140));
  const infoIconX = outputTextRightX + 12;
  const modeTooltipText =
    'Answer-first mode: the diagram selects the highest-scoring candidate, then the chat reply is written to match.';

  return (
    <div className="nn-graph-wrap" ref={containerRef} style={{ position: 'relative' }}>
      <svg
        viewBox={`0 0 ${svgWidth} ${svgHeight}`}
        style={{ width: '100%', height: 'auto', minHeight: 280, display: 'block' }}
        role="img"
        aria-label="Input, Hidden, and Output answer candidate neural diagram"
      >
        <defs>
          <marker id="arrow-hairline" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0.8 L5.5,3 L0,5.2 Z" fill="var(--rule)" />
          </marker>
          <marker id="arrow-muted" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0.8 L5.5,3 L0,5.2 Z" fill="var(--muted-node)" />
          </marker>
          <marker id="arrow-accent" markerWidth="6" markerHeight="6" refX="5" refY="3" orient="auto">
            <path d="M0,0.5 L6,3 L0,5.5 Z" fill="var(--accent)" />
          </marker>
        </defs>

        {/* Subtle vertical column hairlines (no coloured boxes) */}
        <line x1={divider1X} y1="34" x2={divider1X} y2={svgHeight - 10} stroke="var(--rule)" strokeWidth="1" strokeOpacity="0.55" />
        <line x1={divider2X} y1="34" x2={divider2X} y2={svgHeight - 10} stroke="var(--rule)" strokeWidth="1" strokeOpacity="0.55" />

        {/* Sentence-case column labels */}
        <text x={Math.max(46, inputX - 24)} y="20" textAnchor="middle" fontSize="13" fontWeight="500" fill="var(--ink-soft)">
          Input
        </text>
        <text x={hiddenX} y="20" textAnchor="middle" fontSize="13" fontWeight="500" fill="var(--ink-soft)">
          Hidden layer (block {selectedLayer} of {numLayers})
        </text>
        <text x={outputTextRightX} y="20" textAnchor="end" fontSize="13" fontWeight="500" fill="var(--ink-soft)">
          Output — answer candidates
        </text>
        {isAnswerFirst && (
          <g
            tabIndex={0}
            role="button"
            aria-label={modeTooltipText}
            aria-describedby={showModeTooltip ? 'nn-answer-first-tooltip' : undefined}
            style={{ cursor: 'help', outline: 'none' }}
            onMouseEnter={() => setShowModeTooltip(true)}
            onMouseLeave={() => setShowModeTooltip(false)}
            onFocus={() => setShowModeTooltip(true)}
            onBlur={() => setShowModeTooltip(false)}
            onKeyDown={(e) => {
              if (e.key === 'Escape') setShowModeTooltip(false);
            }}
          >
            <title>{modeTooltipText}</title>
            <circle
              cx={infoIconX}
              cy="15.5"
              r="6.5"
              fill={showModeTooltip ? 'var(--accent-soft)' : 'var(--paper)'}
              stroke={showModeTooltip ? 'var(--accent)' : 'var(--ink-soft)'}
              strokeWidth="1.2"
            />
            <circle cx={infoIconX} cy="12.6" r="0.85" fill={showModeTooltip ? 'var(--accent)' : 'var(--ink-soft)'} />
            <line
              x1={infoIconX}
              y1="14.6"
              x2={infoIconX}
              y2="18.6"
              stroke={showModeTooltip ? 'var(--accent)' : 'var(--ink-soft)'}
              strokeWidth="1.3"
              strokeLinecap="round"
            />
          </g>
        )}

        {/* CONNECTIONS LAYER (behind nodes) */}
        <g className="nn-edges">
          {inputToHiddenEdges.map((e) => (
            <line
              key={e.id}
              x1={e.sx}
              y1={e.sy}
              x2={e.tx}
              y2={e.ty}
              stroke="var(--ink-soft)"
              strokeWidth="1"
              strokeOpacity="0.28"
              markerEnd="url(#arrow-hairline)"
            />
          ))}

          {hiddenInternalLinks.map((lnk) => (
            <line
              key={lnk.id}
              x1={lnk.x1}
              y1={lnk.y1}
              x2={lnk.x2}
              y2={lnk.y2}
              stroke="var(--rule)"
              strokeWidth="1.2"
              strokeDasharray="3 3"
            />
          ))}

          {hiddenToOutputNeutral.map((e) => (
            <line
              key={e.id}
              x1={e.sx}
              y1={e.sy}
              x2={e.tx}
              y2={e.ty}
              stroke="var(--muted-node)"
              strokeWidth={e.width}
              strokeOpacity={e.opacity}
              markerEnd="url(#arrow-muted)"
            />
          ))}

          {hiddenToOutputSelected.map((e) => (
            <g key={e.id}>
              <line
                x1={e.sx}
                y1={e.sy}
                x2={e.tx}
                y2={e.ty}
                stroke="var(--accent)"
                strokeWidth={e.width}
                strokeOpacity={e.opacity}
                markerEnd="url(#arrow-accent)"
              />
              <line
                x1={e.sx}
                y1={e.sy}
                x2={e.tx}
                y2={e.ty}
                stroke="var(--accent-soft)"
                strokeWidth="1.4"
                strokeOpacity="0.7"
                className="nn-signal-flow"
              />
            </g>
          ))}
        </g>

        {/* NEURON NODES LAYER */}
        <g className="nn-nodes">
          {inputNodes.map((n) => (
            <g
              key={n.id}
              tabIndex={0}
              role="button"
              aria-label={n.fullLabel}
              style={{ cursor: 'pointer', outline: 'none' }}
              onMouseEnter={() => setFocusedNode(n)}
              onMouseLeave={() => setFocusedNode(null)}
              onFocus={() => setFocusedNode(n)}
              onBlur={() => setFocusedNode(null)}
              onClick={() => onSelectStage && onSelectStage('input')}
            >
              <title>{n.fullLabel}</title>
              <text
                x={n.x - 16}
                y={n.y + 4}
                textAnchor="end"
                fontSize="13"
                fontWeight="500"
                fill="var(--ink)"
              >
                {n.label}
              </text>
              <circle
                cx={n.x}
                cy={n.y}
                r={n.r}
                fill="var(--warm)"
                stroke="var(--surface)"
                strokeWidth="1.5"
                opacity={activeStage === 'input' || activeStage === 'embedding' ? 1 : 0.92}
              />
            </g>
          ))}

          {inputExtraCount > 0 && (
            <text
              x={inputX - 16}
              y={svgHeight - 14}
              textAnchor="end"
              fontSize="11.5"
              fontFamily="var(--font-mono)"
              fill="var(--ink-soft)"
            >
              +{inputExtraCount} more
            </text>
          )}

          {hiddenNodes.map((n) => (
            <g
              key={n.id}
              tabIndex={0}
              role="button"
              aria-label={n.fullLabel}
              style={{ cursor: 'pointer', outline: 'none' }}
              onMouseEnter={() => setFocusedNode(n)}
              onMouseLeave={() => setFocusedNode(null)}
              onFocus={() => setFocusedNode(n)}
              onBlur={() => setFocusedNode(null)}
              onClick={() => onSelectStage && onSelectStage('hidden')}
            >
              <title>{n.fullLabel}</title>
              <circle
                cx={n.x}
                cy={n.y}
                r={n.r}
                fill="var(--hidden)"
                stroke="var(--surface)"
                strokeWidth="1.5"
              />
              {n.val !== null && (
                <text
                  x={n.x}
                  y={n.y + 3.5}
                  textAnchor="middle"
                  fontSize="10"
                  fontWeight="600"
                  fill="var(--surface)"
                  fontFamily="var(--font-mono)"
                >
                  {n.val >= 0 ? '+' : ''}
                  {n.val.toFixed(1)}
                </text>
              )}
            </g>
          ))}

          {outputMode === 'no_entity' ? (
            <g>
              <rect
                x={outputX - 16}
                y={svgHeight / 2 - 30}
                width={svgWidth - outputX}
                height="60"
                rx="6"
                fill="var(--paper)"
                stroke="var(--rule)"
                strokeWidth="1"
              />
              <text
                x={outputX - 16 + (svgWidth - outputX) / 2}
                y={svgHeight / 2 - 4}
                textAnchor="middle"
                fontSize="13"
                fontWeight="600"
                fill="var(--ink)"
              >
                No discrete answer entity
              </text>
              <text
                x={outputX - 16 + (svgWidth - outputX) / 2}
                y={svgHeight / 2 + 15}
                textAnchor="middle"
                fontSize="12"
                fill="var(--ink-soft)"
              >
                Open-ended response
              </text>
            </g>
          ) : (
            outputNodes.map((n) => (
              <g
                key={n.id}
                tabIndex={0}
                role="button"
                aria-label={n.fullLabel}
                style={{ cursor: 'pointer', outline: 'none' }}
                onMouseEnter={() => setFocusedNode(n)}
                onMouseLeave={() => setFocusedNode(null)}
                onFocus={() => setFocusedNode(n)}
                onBlur={() => setFocusedNode(null)}
                onClick={() => onSelectStage && onSelectStage('output')}
              >
                <title>{n.fullLabel}</title>
                {n.isSelected && (
                  <circle
                    cx={n.x}
                    cy={n.y}
                    r={n.r + 2}
                    fill="none"
                    stroke="var(--accent-soft)"
                    strokeWidth="3"
                  />
                )}
                <circle
                  cx={n.x}
                  cy={n.y}
                  r={n.r}
                  fill={n.isSelected ? 'var(--accent)' : 'var(--surface)'}
                  stroke={n.isSelected ? 'var(--accent)' : 'var(--muted-node)'}
                  strokeWidth="1.5"
                />
                <text
                  x={n.x + n.r + 10}
                  y={n.prob !== null || n.isSelected ? n.y - 1 : n.y + 4}
                  textAnchor="start"
                  fontSize="13"
                  fontWeight={n.isSelected ? '600' : '400'}
                  fill={n.placeholder ? 'var(--ink-soft)' : 'var(--ink)'}
                >
                  {truncateLabel(n.label, 22)}
                </text>
                {(n.prob !== null || n.isSelected) && !n.placeholder && (
                  <text
                    x={n.x + n.r + 10}
                    y={n.y + 14}
                    textAnchor="start"
                    fontSize="11.5"
                    fontFamily="var(--font-mono)"
                    fontWeight={n.isSelected ? '600' : '400'}
                    fill={n.isSelected ? 'var(--accent)' : 'var(--ink-soft)'}
                  >
                    {n.prob !== null ? `${(n.prob * 100).toFixed(1)}%` : ''}
                    {n.isSelected ? (n.prob !== null ? ' · Selected' : 'Selected') : ''}
                  </text>
                )}
              </g>
            ))
          )}
        </g>
      </svg>

      {isAnswerFirst && showModeTooltip && (
        <div
          id="nn-answer-first-tooltip"
          role="tooltip"
          style={{
            position: 'absolute',
            top: 30,
            right: 8,
            maxWidth: 290,
            padding: '8px 10px',
            borderRadius: 'var(--radius)',
            border: '1px solid var(--rule)',
            background: 'var(--surface)',
            color: 'var(--ink)',
            fontSize: 12,
            lineHeight: 1.4,
            boxShadow: 'var(--shadow-sm)',
            zIndex: 20,
            pointerEvents: 'none',
          }}
        >
          {modeTooltipText}
        </div>
      )}

      {/* Plain Legend & Hover Focus Readout */}
      <div className="diagram-legend" style={{ marginTop: 6 }}>
        {focusedNode ? (
          <div style={{ color: 'var(--ink)', fontWeight: 500 }}>{focusedNode.fullLabel}</div>
        ) : (
          <div>
            <div>
              Showing 5 of <span className="mono">{dimTotal}</span> sampled hidden dimensions (highest |activation|, deterministic
              {l2Display !== undefined ? (
                <>
                  {' '}
                  · block <span className="mono">{selectedLayer}</span> L2=<span className="mono">{l2Display}</span>
                </>
              ) : null}
              ).
            </div>
            <div style={{ marginTop: 2 }}>
              Verified: sampled hidden activations{isScoringDone ? ' and candidate scores' : ''}.
              Derived: hidden→output edges from candidate probability. Illustrative: input→hidden edges.
              {isScoringDone
                ? ' Candidates ranked by average per-token log-probability under the same prompt. Percentages show share among the candidates shown, not the chance the model says it.'
                : ''}
            </div>
            {(entityState?.candidateNote || entityState?.fallbackNote) && (
              <div style={{ marginTop: 3, color: 'var(--warm)' }}>
                {entityState.candidateNote || entityState.fallbackNote}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}

export default function NeuralNetworkVisualization({
  architecture,
  session,
  layerDetail,
  selectedLayer,
  onSelectLayer,
  activeStage,
  isGenerating,
  attentionData,
  selectedAttnLayer,
  entityState,
  onRetryScoring,
  onNavigateWhyAnswer,
}) {
  const [showInputDetails, setShowInputDetails] = useState(false);
  const [tokensExpanded, setTokensExpanded] = useState(false);
  const [selectedStepIdx, setSelectedStepIdx] = useState(0);

  const steps = session?.generation_steps || [];
  useEffect(() => {
    setSelectedStepIdx(0);
  }, [session?.session_id]);

  const numLayers =
    entityState?.hidden?.blocks_total ||
    architecture?.num_hidden_layers ||
    (session?.layer_summaries?.length ? session.layer_summaries.length - 1 : 28);

  const layerSummaries = session?.layer_summaries || [];
  const currentLayerSummary =
    layerSummaries.find((l) => l.layer_index === selectedLayer) || layerSummaries[0];

  const activeStats =
    layerDetail && layerDetail.layer_index === selectedLayer
      ? layerDetail
      : currentLayerSummary;

  const isHiddenUnavailable = session?.capabilities && !session.capabilities.hidden_states;
  const isLogitsUnavailable = session?.capabilities && !session.capabilities.logits;

  const displayInputTokens = useMemo(() => {
    const details = session?.embedding_info?.token_details || [];
    if (!details.length) return [];
    const span = session?.user_token_span;
    if (Array.isArray(span) && span.length === 2 && span[1] > span[0]) {
      const sliced = details.slice(span[0], span[1]);
      if (sliced.length > 0) return sliced;
    }
    return details.slice(-18);
  }, [session?.embedding_info, session?.user_token_span]);

  const topAttentionPairs = useMemo(() => {
    if (!attentionData?.matrix?.length || !attentionData?.tokens?.length) return [];
    const tokens = attentionData.tokens;
    const mat = attentionData.matrix;
    const lastRow = mat[mat.length - 1] || [];
    return lastRow
      .map((weight, j) => ({ token: tokens[j], weight }))
      .sort((a, b) => b.weight - a.weight)
      .slice(0, 4);
  }, [attentionData]);

  const clampedStepIdx = steps.length ? Math.min(selectedStepIdx, steps.length - 1) : 0;
  const inspectedStep = steps.length ? steps[clampedStepIdx] : null;
  const topCandidates = (inspectedStep?.candidates || []).slice(0, 5);

  const selectedEntity = entityState?.selected;
  const sampledDims =
    entityState?.hidden?.block === selectedLayer && entityState?.hidden?.sampled?.length
      ? entityState.hidden.sampled
      : currentLayerSummary?.top_dims || [];

  const isPendingStage = entityState?.status === 'running';
  const hasStageError = entityState?.status === 'partial_error' && entityState?.error;

  return (
    <section className="diagram-panel" aria-label="NeuralTrace diagram">
      <div className="diagram-header">
        <h3 className="panel-title">Trace diagram</h3>

        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          <select
            className="select-input"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12.5 }}
            value={selectedLayer}
            onChange={(e) => onSelectLayer(parseInt(e.target.value, 10))}
            aria-label="Inspect hidden block"
          >
            <option value={0}>Embedding (L0)</option>
            {Array.from({ length: numLayers || 28 }, (_, i) => i + 1).map((idx) => (
              <option key={idx} value={idx}>
                Hidden block {idx} of {numLayers || '?'}
              </option>
            ))}
          </select>

          {session?.response && onNavigateWhyAnswer && (
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={onNavigateWhyAnswer}
            >
              Why This Answer?
            </button>
          )}
        </div>
      </div>

      <div className="diagram-body">
        {/* Question Strip + Quiet Stage Status Line */}
        <div className="question-strip">
          <div style={{ minWidth: 0, flex: 1 }}>
            <div className="question-label">Question</div>
            <div className="question-text">
              {session?.prompt ||
                'Ask a question in the conversation panel to trace input words, hidden activations, and candidate answers.'}
            </div>
          </div>
        </div>

        {(isPendingStage || hasStageError) && (
          <div className="stage-status-line" role="status">
            {isPendingStage ? (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6, color: 'var(--accent)' }}>
                <Loader2 size={13} className="spin" />
                <span>{entityState.stageLabel}</span>
              </span>
            ) : (
              <span style={{ color: 'var(--warm)' }}>{entityState.error}</span>
            )}

            {hasStageError && onRetryScoring && (
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={onRetryScoring}
              >
                <RotateCcw size={12} />
                <span>Retry scoring</span>
              </button>
            )}
          </div>
        )}

        {/* PRIMARY GRAPHICAL 3-COLUMN NEURAL NETWORK DIAGRAM */}
        <NeuralNetworkSvg
          architecture={architecture}
          session={session}
          currentLayerSummary={activeStats}
          entityState={entityState}
          activeStage={activeStage}
          isGenerating={isGenerating}
          selectedLayer={selectedLayer}
        />

        {/* ONE-LINE SELECTED ANSWER CAPTION (NO DUPLICATE GENERATED ANSWER BOX) */}
        <div className="selected-answer-caption">
          <div>
            {selectedEntity ? (
              <span style={{ display: 'inline-flex', flexDirection: 'column', gap: 2 }}>
                <span>
                  Selected answer:{' '}
                  <strong style={{ color: 'var(--accent)', fontWeight: 600 }}>{selectedEntity}</strong>
                  {(entityState?.selectedBeforeReply || entityState?.traceMode === 'answer_first') && (
                    <span style={{ marginLeft: 8, fontSize: 12, color: 'var(--ink-soft)' }}>
                      (chosen before the reply was written; reply conditioned on this choice)
                    </span>
                  )}
                  {entityState?.traceMode === 'natural' && entityState?.lowerScoringChosen && (
                    <span style={{ marginLeft: 8, fontSize: 12, color: 'var(--warm)' }}>
                      (The model chose a lower-scoring candidate (sampling))
                    </span>
                  )}
                </span>
                <svg width="160" height="5" viewBox="0 0 160 5" aria-hidden="true" style={{ display: 'block' }}>
                  <path
                    d="M 2 3.2 Q 48 1.2, 92 3.0 T 158 2.4"
                    fill="none"
                    stroke="var(--accent)"
                    strokeWidth="1.2"
                    strokeLinecap="round"
                    opacity="0.65"
                  />
                </svg>
              </span>
            ) : entityState?.noDiscreteEntity ? (
              <span style={{ color: 'var(--ink-soft)' }}>
                Selected answer: open-ended response (no discrete entity)
              </span>
            ) : (
              <span style={{ color: 'var(--ink-soft)' }}>
                Selected answer:{' '}
                {entityState?.traceMode === 'answer_first'
                  ? 'tracing candidate answers…'
                  : 'waiting for model output'}
              </span>
            )}
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            {typeof entityState?.timingsMs?.send_to_selected_ms === 'number' && (
              <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-soft)' }}>
                Send→selected {(entityState.timingsMs.send_to_selected_ms / 1000).toFixed(2)}s
                {typeof entityState?.timingsMs?.send_to_first_token_ms === 'number'
                  ? ` · Send→1st tok ${(entityState.timingsMs.send_to_first_token_ms / 1000).toFixed(2)}s`
                  : ''}
              </span>
            )}
            {session?.metrics && (
              <span className="mono" style={{ fontSize: 12, color: 'var(--ink-soft)' }}>
                {session.metrics.output_token_count} tokens · {session.metrics.tokens_per_second} tok/s
              </span>
            )}
          </div>
        </div>

        {/* HIDDEN LAYER ACTIVATIONS (Reflows cleanly below diagram with no gap) */}
        {isHiddenUnavailable ? (
          <div className="notice-box notice-warn">
            <span>Hidden-state tensor statistics are unavailable for this runtime (Ollama).</span>
          </div>
        ) : activeStats ? (
          <div className="section-divider" style={{ borderTop: 'none', paddingTop: 0 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 6 }}>
              <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--ink)' }}>
                Hidden layer activations ({selectedLayer === 0 ? 'Embedding L0' : `Block ${selectedLayer} of ${numLayers}`})
              </span>
              {topAttentionPairs.length > 0 && (
                <span className="mono" style={{ fontSize: 11.5, color: 'var(--ink-soft)' }}>
                  Attn block {selectedAttnLayer + 1}:{' '}
                  {topAttentionPairs
                    .slice(0, 2)
                    .map((p) => `${JSON.stringify(p.token)} ${(p.weight * 100).toFixed(0)}%`)
                    .join(' · ')}
                </span>
              )}
            </div>

            <div className="stats-row">
              <div className="stat-cell">
                <div className="kv-label">Mean</div>
                <div className="kv-val mono">{activeStats.mean}</div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">Std dev</div>
                <div className="kv-val mono">{activeStats.std}</div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">Min..Max</div>
                <div className="kv-val mono">
                  {activeStats.min}..{activeStats.max}
                </div>
              </div>
              <div className="stat-cell">
                <div className="kv-label">L2 norm</div>
                <div className="kv-val mono">{activeStats.l2_norm}</div>
              </div>
            </div>

            {sampledDims.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12, color: 'var(--ink-soft)', display: 'flex', flexWrap: 'wrap', gap: '4px 10px' }}>
                <span>5/{architecture?.hidden_size || 1536} sampled dims:</span>
                {sampledDims.slice(0, 5).map((d) => (
                  <span key={d.index} className="mono" style={{ color: 'var(--ink)' }}>
                    #{d.index}: {d.value >= 0 ? '+' : ''}
                    {d.value}
                  </span>
                ))}
              </div>
            )}
          </div>
        ) : null}

        {/* EXPANDABLE INPUT TOKENS & SEPARATE NEXT-TOKEN STEP PANEL */}
        <div className="section-divider" style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div>
            <button
              type="button"
              className="expander-btn"
              onClick={() => setShowInputDetails((v) => !v)}
              aria-expanded={showInputDetails}
            >
              <span>
                Raw input subword tokens &amp; embeddings{' '}
                {displayInputTokens.length > 0 ? `(${displayInputTokens.length} tokens)` : ''}
              </span>
              {showInputDetails ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </button>

            {showInputDetails && (
              <div className="expander-body">
                {displayInputTokens.length > 0 ? (
                  <>
                    <div className="token-chip-list" style={{ maxHeight: 78, overflowY: 'auto', marginBottom: 6 }}>
                      {displayInputTokens.map((t) => (
                        <span
                          key={t.position}
                          className="token-chip mono"
                          title={`Token ID: #${t.token_id} | L2=${t.l2_norm}`}
                        >
                          <span>{t.token.replace(/\n/g, '↵') || '·'}</span>
                          <span style={{ color: 'var(--warm)', fontSize: 11 }}>#{t.token_id}</span>
                        </span>
                      ))}
                    </div>
                    {session?.embedding_info?.embedding_shape && (
                      <div className="mono" style={{ fontSize: 11.5, color: 'var(--ink-soft)' }}>
                        Embedding tensor: [{session.embedding_info.embedding_shape.join(' × ')}] · Preview: [
                        {(displayInputTokens[0]?.preview_dims || []).slice(0, 4).join(', ')}, …]
                      </div>
                    )}
                  </>
                ) : (
                  <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                    Send a question to inspect raw tokenized IDs and embedding dimensions.
                  </div>
                )}
              </div>
            )}
          </div>

          <div>
            <button
              type="button"
              className="expander-btn"
              onClick={() => setTokensExpanded((v) => !v)}
              aria-expanded={tokensExpanded}
            >
              <span>
                Next-token prediction at step {clampedStepIdx + 1}{' '}
                {steps.length > 0 ? `(token-level view · ${steps.length} steps)` : ''}
              </span>
              {tokensExpanded ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
            </button>

            {tokensExpanded && (
              <div className="expander-body">
                {isLogitsUnavailable ? (
                  <div className="notice-box notice-warn">
                    <span>Next-token probabilities are unavailable for Ollama models.</span>
                  </div>
                ) : steps.length === 0 ? (
                  <div style={{ fontSize: 12.5, color: 'var(--ink-soft)' }}>
                    Send a message to inspect token-level softmax probabilities at step 1 and subsequent steps.
                  </div>
                ) : (
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 6 }}>
                      <span style={{ fontSize: 12.5, fontWeight: 500, color: 'var(--ink-soft)' }}>
                        Generated tokens (token-level view, separate from Output candidates):
                      </span>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          style={{ padding: '2px 6px' }}
                          disabled={clampedStepIdx <= 0}
                          onClick={() => setSelectedStepIdx((i) => Math.max(0, i - 1))}
                          aria-label="Previous step"
                        >
                          <ChevronLeft size={13} />
                        </button>
                        <span className="mono" style={{ fontSize: 12 }}>
                          Step {clampedStepIdx + 1} / {steps.length}
                        </span>
                        <button
                          type="button"
                          className="btn btn-secondary btn-sm"
                          style={{ padding: '2px 6px' }}
                          disabled={clampedStepIdx >= steps.length - 1}
                          onClick={() => setSelectedStepIdx((i) => Math.min(steps.length - 1, i + 1))}
                          aria-label="Next step"
                        >
                          <ChevronRight size={13} />
                        </button>
                      </div>
                    </div>

                    <div className="token-chip-list" style={{ maxHeight: 68, overflowY: 'auto' }}>
                      {steps.map((s, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => setSelectedStepIdx(idx)}
                          className={`token-chip token-chip-btn mono ${idx === clampedStepIdx ? 'selected' : ''}`}
                        >
                          {s.selected_token.replace(/\n/g, '↵') || '·'}
                        </button>
                      ))}
                    </div>

                    {inspectedStep && (
                      <div style={{ borderTop: '1px solid var(--rule)', paddingTop: 8 }}>
                        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12, marginBottom: 6, color: 'var(--ink)', flexWrap: 'wrap', gap: 6 }}>
                          <span>Next-token top-k at step {clampedStepIdx + 1}</span>
                          <span className="mono" style={{ color: 'var(--accent)' }}>
                            Selected: {JSON.stringify(inspectedStep.selected_token)} (p=
                            {(inspectedStep.selected_probability * 100).toFixed(2)}%, z=
                            {inspectedStep.selected_logit})
                          </span>
                        </div>
                        {topCandidates.map((c, idx) => {
                          const pct = Math.max(0, Math.min(100, c.probability * 100));
                          const isChosen = c.token_id === inspectedStep.selected_token_id;
                          return (
                            <div key={idx} className="nn-prob-row">
                              <span
                                className="mono"
                                style={{
                                  overflow: 'hidden',
                                  textOverflow: 'ellipsis',
                                  whiteSpace: 'nowrap',
                                  fontWeight: isChosen ? 600 : 400,
                                  color: isChosen ? 'var(--accent)' : 'var(--ink)',
                                }}
                                title={c.token}
                              >
                                {c.token.replace(/\n/g, '↵') || '·'}
                              </span>
                              <div className="nn-prob-bar-track">
                                <div
                                  className="nn-prob-bar-fill"
                                  style={{
                                    width: `${Math.max(2, pct)}%`,
                                    background: isChosen ? 'var(--accent)' : 'var(--muted-node)',
                                  }}
                                />
                              </div>
                              <span className="mono" style={{ textAlign: 'right', fontSize: 11.5, color: 'var(--ink-soft)' }}>
                                {pct.toFixed(1)}%
                              </span>
                            </div>
                          );
                        })}
                      </div>
                    )}
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
