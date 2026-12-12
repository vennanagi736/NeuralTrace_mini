import assert from 'node:assert/strict';
import test from 'node:test';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import esbuild from 'esbuild';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const compPath = path.resolve(__dirname, '../src/components/NeuralNetworkVisualization.jsx');
const stagePath = path.resolve(__dirname, '../src/utils/entityStageState.js');
const outCompPath = path.resolve(__dirname, '.compiled_nn.mjs');
const outStagePath = path.resolve(__dirname, '.compiled_stage.mjs');

async function loadModules() {
  await esbuild.build({
    entryPoints: [compPath],
    bundle: true,
    outfile: outCompPath,
    format: 'esm',
    platform: 'node',
    external: ['react', 'react-dom', 'react-dom/server', 'lucide-react'],
  });
  await esbuild.build({
    entryPoints: [stagePath],
    bundle: true,
    outfile: outStagePath,
    format: 'esm',
    platform: 'node',
  });
  const compMod = await import(pathToFileURL(outCompPath).href);
  const stageMod = await import(pathToFileURL(outStagePath).href);
  return { ...compMod, ...stageMod };
}

test.after(() => {
  for (const p of [outCompPath, outStagePath]) {
    if (fs.existsSync(p)) fs.unlinkSync(p);
  }
});

test('Natural mode stage merging progresses cleanly 0 -> 1 -> 2 -> 3 and ignores stale request_id', async () => {
  const { createInitialEntityState, mergeEntityJobUpdate, buildStagedOutputSlots } =
    await loadModules();

  let state = createInitialEntityState('req-2', 'natural');
  assert.equal(state.stage, 0);
  assert.equal(buildStagedOutputSlots(state).slots[0].label, 'Waiting for answer…');

  // Stale update from an older request_id MUST be ignored
  const stale = mergeEntityJobUpdate(state, {
    request_id: 'req-1',
    stage: 3,
    status: 'done',
    selected: 'StaleEntity',
    candidates: ['StaleEntity', 'StalePeer'],
    probs: [{ name: 'StaleEntity', prob: 0.9, score_logprob: -1.0, selected: true }],
  });
  assert.equal(stale.selected, null);
  assert.equal(stale.stage, 0);

  // Stage 1 arrives for req-2: selected entity visible immediately before alternatives or probs
  state = mergeEntityJobUpdate(state, {
    request_id: 'req-2',
    job_id: 'job-2',
    stage: 2,
    status: 'running',
    stage_label: 'Finding alternatives…',
    selected: 'FreshAlpha',
    candidates: ['FreshAlpha'],
  });
  assert.equal(state.selected, 'FreshAlpha');
  const stage1Slots = buildStagedOutputSlots(state).slots;
  assert.equal(stage1Slots[0].label, 'FreshAlpha');
  assert.equal(stage1Slots[0].isSelected, true);
  assert.equal(stage1Slots[0].prob, null);
  assert.equal(stage1Slots[1].label, 'Finding alternative…');

  // Stage 2 arrives: peer names appear without percentages yet
  state = mergeEntityJobUpdate(state, {
    request_id: 'req-2',
    stage: 3,
    status: 'running',
    stage_label: 'Scoring candidates…',
    candidates: ['FreshAlpha', 'FreshBeta', 'FreshGamma'],
  });
  const stage2Slots = buildStagedOutputSlots(state).slots;
  assert.deepEqual(
    stage2Slots.map((s) => s.label),
    ['FreshAlpha', 'FreshBeta', 'FreshGamma']
  );
  assert.equal(stage2Slots[1].prob, null);

  // Stage 3 partial + final scores arrive
  state = mergeEntityJobUpdate(state, {
    request_id: 'req-2',
    stage: 3,
    status: 'done',
    stage_label: 'Complete',
    probs: [
      { name: 'FreshAlpha', prob: 0.65, score_logprob: -4.1, selected: true },
      { name: 'FreshBeta', prob: 0.25, score_logprob: -5.0, selected: false },
      { name: 'FreshGamma', prob: 0.1, score_logprob: -5.9, selected: false },
    ],
  });
  const stage3Slots = buildStagedOutputSlots(state).slots;
  assert.equal(stage3Slots[0].prob, 0.65);
  assert.equal(stage3Slots[1].prob, 0.25);
});

test('NeuralNetworkVisualization renders dynamic candidates without duplicate Generated Answer box', async () => {
  const React = (await import('react')).default;
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { default: NeuralNetworkVisualization, mergeTokensClient } = await loadModules();

  const merged = mergeTokensClient(['What', ' is', ' in', ' m', 'umbai', '?'], null, 6);
  assert.ok(merged.words.some((w) => w.text === 'mumbai'));

  const html = renderToStaticMarkup(
    React.createElement(NeuralNetworkVisualization, {
      architecture: { num_hidden_layers: 28, hidden_size: 1536 },
      session: {
        session_id: 's1',
        prompt: 'What is a custom dynamic item?',
        response: 'Full repeated answer text should not appear in diagram.',
        input_tokens: ['What', ' is', ' Dynamic'],
        metrics: { output_token_count: 14, tokens_per_second: 1.8 },
        generation_steps: [
          {
            step: 0,
            selected_token_id: 1,
            selected_token: 'The',
            selected_probability: 0.417,
            selected_logit: 12.1,
            candidates: [{ token_id: 1, token: 'The', probability: 0.417, logit: 12.1 }],
          },
        ],
        layer_summaries: [
          {
            layer_index: 1,
            name: 'Block 1',
            shape: [1, 3, 1536],
            mean: 0.01,
            std: 0.5,
            min: -2.0,
            max: 2.0,
            l2_norm: 22.4,
            top_dims: [
              { index: 11, value: 2.4 },
              { index: 55, value: -1.8 },
              { index: 102, value: 1.2 },
              { index: 204, value: -0.9 },
              { index: 300, value: 0.7 },
            ],
          },
        ],
      },
      selectedLayer: 1,
      onSelectLayer: () => {},
      entityState: {
        requestId: 'r1',
        stage: 3,
        status: 'done',
        stageLabel: 'Complete',
        selected: 'DynamicAlpha',
        candidates: ['DynamicAlpha', 'DynamicBeta', 'DynamicGamma'],
        probs: [
          { name: 'DynamicAlpha', score_logprob: -4.2, prob: 0.62, selected: true },
          { name: 'DynamicBeta', score_logprob: -4.9, prob: 0.25, selected: false },
          { name: 'DynamicGamma', score_logprob: -5.6, prob: 0.13, selected: false },
        ],
        inputWords: [
          { text: 'custom', tokens: [' custom'] },
          { text: 'dynamic', tokens: [' dynamic'] },
        ],
        inputWordsExtraCount: 0,
        hidden: {
          block: 1,
          blocks_total: 28,
          dim: 1536,
          sampled: [
            { index: 11, value: 2.4 },
            { index: 55, value: -1.8 },
            { index: 102, value: 1.2 },
            { index: 204, value: -0.9 },
            { index: 300, value: 0.7 },
          ],
          l2: 22.4,
        },
        provenance: {
          candidate_scores: 'verified',
          hidden_activations: 'verified',
          edges_input_hidden: 'illustrative',
          edges_hidden_output: 'derived_from_candidate_prob',
        },
        noDiscreteEntity: false,
      },
    })
  );

  assert.match(html, /Output — answer candidates/);
  assert.match(html, /DynamicAlpha/);
  assert.match(html, /DynamicBeta/);
  assert.match(html, /62\.0% · Selected/);
  assert.match(html, /Selected answer:.*DynamicAlpha/);
  assert.doesNotMatch(html, /Full repeated answer text should not appear in diagram/);
  assert.doesNotMatch(html, /Vada Pav|Maruti|Paris/);
});

test('NeuralNetworkVisualization shows graceful fallback when noDiscreteEntity is true', async () => {
  const React = (await import('react')).default;
  const { renderToStaticMarkup } = await import('react-dom/server');
  const { default: NeuralNetworkVisualization } = await loadModules();

  const html = renderToStaticMarkup(
    React.createElement(NeuralNetworkVisualization, {
      architecture: { num_hidden_layers: 28, hidden_size: 1536 },
      session: {
        session_id: 's2',
        prompt: 'Explain how photosynthesis works',
        response: 'Photosynthesis converts sunlight into chemical energy.',
        input_tokens: ['Explain', ' photosynthesis'],
      },
      selectedLayer: 1,
      onSelectLayer: () => {},
      entityState: {
        requestId: 'r2',
        stage: 3,
        status: 'done',
        inputWords: [{ text: 'photosynthesis', tokens: [' photo', 'synthesis'] }],
        candidates: [],
        noDiscreteEntity: true,
        provenance: {
          candidate_scores: 'unavailable',
          hidden_activations: 'unavailable',
          edges_input_hidden: 'illustrative',
          edges_hidden_output: 'illustrative',
        },
      },
    })
  );

  assert.match(html, /No discrete answer entity/);
});

test('Answer-first mode shows candidates, selects before reply, and displays honesty labels', async () => {
  const React = (await import('react')).default;
  const { renderToStaticMarkup } = await import('react-dom/server');
  const {
    default: NeuralNetworkVisualization,
    createInitialEntityState,
    mergeEntityJobUpdate,
    buildStagedOutputSlots,
  } = await loadModules();

  let state = createInitialEntityState('req-af', 'answer_first', 'most_likely');
  assert.equal(buildStagedOutputSlots(state).slots[0].label, 'Tracing the answer…');

  // Stage 2: candidates appear before scores or selection
  state = mergeEntityJobUpdate(state, {
    request_id: 'req-af',
    stage: 2,
    status: 'running',
    stage_label: 'Scoring candidates…',
    candidates: ['Tata Nano', 'Maruti Suzuki Swift', 'Honda City', 'Hyundai i20'],
    probs: [],
  });
  const stage2 = buildStagedOutputSlots(state).slots;
  assert.equal(stage2.length, 4);
  assert.equal(stage2[0].prob, null);
  assert.equal(stage2[0].isSelected, false);

  // Stage 3: selected BEFORE reply exists
  state = mergeEntityJobUpdate(state, {
    request_id: 'req-af',
    stage: 3,
    status: 'done',
    stage_label: 'Writing the reply…',
    selected: 'Maruti Suzuki Swift',
    selected_before_reply: true,
    candidates: ['Maruti Suzuki Swift', 'Tata Nano', 'Honda City', 'Hyundai i20'],
    probs: [
      { name: 'Maruti Suzuki Swift', score_logprob: -3.1, mean_logprob: -3.1, sum_logprob: -12.4, token_count: 4, prob: 0.45, selected: true },
      { name: 'Tata Nano', score_logprob: -3.4, mean_logprob: -3.4, sum_logprob: -10.2, token_count: 3, prob: 0.33, selected: false },
      { name: 'Honda City', score_logprob: -4.0, mean_logprob: -4.0, sum_logprob: -8.0, token_count: 2, prob: 0.14, selected: false },
      { name: 'Hyundai i20', score_logprob: -4.6, mean_logprob: -4.6, sum_logprob: -13.8, token_count: 3, prob: 0.08, selected: false },
    ],
    timings_ms: { send_to_selected_ms: 2150, send_to_first_token_ms: 3400 },
    provenance: {
      candidate_scores: 'verified',
      hidden_activations: 'verified',
      edges_input_hidden: 'illustrative',
      edges_hidden_output: 'derived_from_candidate_prob',
    },
  });

  const html = renderToStaticMarkup(
    React.createElement(NeuralNetworkVisualization, {
      architecture: { num_hidden_layers: 28, hidden_size: 1536 },
      session: {
        session_id: 's-af',
        prompt: 'Which is the most famous car in India?',
        response: '',
        input_tokens: ['Which', ' car', ' India'],
        trace_mode: 'answer_first',
      },
      selectedLayer: 1,
      onSelectLayer: () => {},
      entityState: state,
    })
  );

  assert.doesNotMatch(html, /Answer-first: the diagram selects, the chat follows/);
  assert.match(html, /Output — answer candidates/);
  assert.match(html, /Answer-first mode: the diagram selects the highest-scoring candidate, then the chat reply is written to match\./);
  assert.match(html, /chosen before the reply was written/);
  assert.match(html, /45\.0% · Selected/);
  assert.match(html, /average per-token log-probability/);
  assert.match(html, /share among the candidates shown, not the chance the model says it/);

  const naturalHtml = renderToStaticMarkup(
    React.createElement(NeuralNetworkVisualization, {
      architecture: { num_hidden_layers: 28, hidden_size: 1536 },
      session: {
        session_id: 's-nat',
        prompt: 'What is the capital of France?',
        response: 'Paris.',
        input_tokens: ['What', ' capital', ' France'],
        trace_mode: 'natural',
      },
      selectedLayer: 1,
      onSelectLayer: () => {},
      entityState: { ...state, traceMode: 'natural', selectedBeforeReply: false },
    })
  );
  assert.doesNotMatch(naturalHtml, /Answer-first mode: the diagram selects the highest-scoring candidate/);
});
