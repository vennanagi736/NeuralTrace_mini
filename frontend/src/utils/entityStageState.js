/**
 * Pure staged-update state helpers for NeuralTrace's progressive
 * Input -> Hidden -> Output entity extraction and scoring pipeline.
 */

export function createInitialEntityState(
  requestId = null,
  traceMode = 'answer_first',
  selectionMode = 'most_likely'
) {
  return {
    requestId,
    jobId: null,
    stage: 0,
    status: 'waiting', // waiting | running | done | partial_error | cancelled
    stageLabel: traceMode === 'answer_first' ? 'Tracing the answer…' : 'Waiting for answer…',
    traceMode,
    selectionMode,
    selectedBeforeReply: false,
    lowerScoringChosen: false,
    verificationStatus: null,
    fallbackNote: null,
    candidateNote: null,
    selected: null,
    candidates: [],
    probs: [],
    noDiscreteEntity: false,
    error: null,
    timedOut: false,
    inputWords: [],
    inputWordsExtraCount: 0,
    hidden: null,
    provenance: {
      candidate_scores: 'pending',
      hidden_activations: 'unavailable',
      edges_input_hidden: 'illustrative',
      edges_hidden_output: 'illustrative',
    },
    stageTimingsMs: {},
    timingsMs: {},
  };
}

/**
 * Merge a backend job or SSE entity_update snapshot into the current stage state.
 * Strictly ignores stale updates whose `request_id` does not match `currentState.requestId`.
 */
export function mergeEntityJobUpdate(currentState, incomingJob) {
  if (!incomingJob) return currentState;
  if (
    currentState?.requestId &&
    incomingJob.request_id &&
    incomingJob.request_id !== currentState.requestId
  ) {
    return currentState;
  }

  const nextCandidates =
    Array.isArray(incomingJob.candidates) && incomingJob.candidates.length > 0
      ? incomingJob.candidates
      : currentState.candidates;

  const nextSelected =
    incomingJob.selected !== undefined && incomingJob.selected !== null
      ? incomingJob.selected
      : currentState.selected;

  const nextProbs =
    Array.isArray(incomingJob.probs) && incomingJob.probs.length > 0
      ? incomingJob.probs
      : currentState.probs;

  return {
    ...currentState,
    jobId: incomingJob.job_id || currentState.jobId,
    stage: typeof incomingJob.stage === 'number' ? incomingJob.stage : currentState.stage,
    status: incomingJob.status || currentState.status,
    stageLabel: incomingJob.stage_label || currentState.stageLabel,
    traceMode: incomingJob.trace_mode || currentState.traceMode,
    selectionMode: incomingJob.selection_mode || currentState.selectionMode,
    selectedBeforeReply:
      typeof incomingJob.selected_before_reply === 'boolean'
        ? incomingJob.selected_before_reply
        : currentState.selectedBeforeReply,
    lowerScoringChosen:
      typeof incomingJob.lower_scoring_chosen === 'boolean'
        ? incomingJob.lower_scoring_chosen
        : currentState.lowerScoringChosen,
    verificationStatus:
      incomingJob.verification_status !== undefined
        ? incomingJob.verification_status
        : currentState.verificationStatus,
    fallbackNote:
      incomingJob.fallback_note !== undefined
        ? incomingJob.fallback_note
        : currentState.fallbackNote,
    candidateNote:
      incomingJob.candidate_note !== undefined
        ? incomingJob.candidate_note
        : currentState.candidateNote,
    selected: nextSelected,
    candidates: nextCandidates,
    probs: nextProbs,
    noDiscreteEntity:
      typeof incomingJob.no_discrete_entity === 'boolean'
        ? incomingJob.no_discrete_entity
        : currentState.noDiscreteEntity,
    error: incomingJob.error ?? null,
    timedOut: Boolean(incomingJob.timed_out),
    inputWords:
      Array.isArray(incomingJob.input_words) && incomingJob.input_words.length > 0
        ? incomingJob.input_words
        : currentState.inputWords,
    inputWordsExtraCount:
      typeof incomingJob.input_words_extra_count === 'number'
        ? incomingJob.input_words_extra_count
        : currentState.inputWordsExtraCount,
    hidden: incomingJob.hidden || currentState.hidden,
    provenance: incomingJob.provenance || currentState.provenance,
    stageTimingsMs: incomingJob.stage_timings_ms || currentState.stageTimingsMs,
    timingsMs: incomingJob.timings_ms
      ? { ...(currentState.timingsMs || {}), ...incomingJob.timings_ms }
      : currentState.timingsMs,
  };
}

/**
 * Build the list of displayable output neurons for any stage (0, 1, 2, 3)
 * without blocking earlier stages on later ones.
 */
export function buildStagedOutputSlots(entityState) {
  if (!entityState) {
    return { mode: 'idle', slots: [] };
  }

  if (entityState.noDiscreteEntity) {
    return { mode: 'no_entity', slots: [] };
  }

  const { stage, status, selected, candidates, probs, traceMode } = entityState;

  // Map scored probabilities by normalized name
  const probMap = new Map();
  for (const p of probs || []) {
    if (p && p.name) {
      probMap.set(p.name.toLowerCase(), p);
    }
  }

  // Stage 0: waiting for candidate helper (answer_first) or answer generation (natural)
  if (stage === 0) {
    const firstLabel = traceMode === 'answer_first' ? 'Tracing the answer…' : 'Waiting for answer…';
    return {
      mode: 'waiting',
      slots: [0, 1, 2, 3, 4].map((i) => ({
        id: `wait-${i}`,
        label: i === 0 ? firstLabel : 'Waiting…',
        isSelected: false,
        prob: null,
        scoreLogprob: null,
        placeholder: true,
      })),
    };
  }

  // Stage 1 running before selected entity or candidate list has arrived
  if (stage === 1 && !selected && (!candidates || candidates.length === 0) && status === 'running') {
    const label0 = traceMode === 'answer_first' ? 'Finding candidates…' : 'Identifying answer…';
    return {
      mode: 'identifying',
      slots: [
        {
          id: 'ident-0',
          label: label0,
          isSelected: false,
          prob: null,
          scoreLogprob: null,
          placeholder: true,
          identifying: true,
        },
        ...[1, 2, 3, 4].map((i) => ({
          id: `wait-${i}`,
          label: 'Waiting…',
          isSelected: false,
          prob: null,
          scoreLogprob: null,
          placeholder: true,
        })),
      ],
    };
  }

  // Stage 1 complete / Stage 2 / Stage 3: show candidate names (and selected once chosen)
  const names = [];
  if (selected) names.push(selected);
  for (const c of candidates || []) {
    if (!names.some((n) => n.toLowerCase() === c.toLowerCase())) {
      names.push(c);
    }
  }

  if (names.length === 0) {
    return { mode: 'idle', slots: [] };
  }

  // In Answer-first mode, if scores are available, order by scored order (probs)
  const orderedNames =
    probs && probs.length > 0 && traceMode === 'answer_first'
      ? probs.map((p) => p.name).filter(Boolean)
      : names;

  const slots = orderedNames.slice(0, 5).map((name, idx) => {
    const scored = probMap.get(name.toLowerCase());
    const isSel = Boolean(
      (selected && name.toLowerCase() === selected.toLowerCase()) || scored?.selected
    );
    return {
      id: `cand-${idx}`,
      label: name,
      isSelected: isSel,
      prob: typeof scored?.prob === 'number' ? scored.prob : null,
      scoreLogprob: typeof scored?.score_logprob === 'number' ? scored.score_logprob : null,
      meanLogprob: typeof scored?.mean_logprob === 'number' ? scored.mean_logprob : null,
      sumLogprob: typeof scored?.sum_logprob === 'number' ? scored.sum_logprob : null,
      tokenCount: typeof scored?.token_count === 'number' ? scored.token_count : null,
      placeholder: false,
    };
  });

  // If Stage 2 is still finding alternatives in Natural mode, keep neutral placeholder slots visible
  if (stage === 2 && status === 'running' && traceMode === 'natural') {
    while (slots.length < 5) {
      slots.push({
        id: `alt-wait-${slots.length}`,
        label: 'Finding alternative…',
        isSelected: false,
        prob: null,
        scoreLogprob: null,
        placeholder: true,
      });
    }
  }

  return { mode: 'active', slots };
}
