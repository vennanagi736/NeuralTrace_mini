/**
 * NeuralTrace API Client & SSE Streaming Service
 */

const API_BASE = '/api';

async function requestJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const err = await res.json();
      detail = err.detail || err.message || detail;
    } catch {
      // ignore json parse error
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  health: () => requestJson('/health'),
  listModels: () => requestJson('/models'),
  getModelStatus: () => requestJson('/models/status'),
  loadModel: (modelId, dtype = null, localFilesOnly = true) =>
    requestJson('/models/load', {
      method: 'POST',
      body: JSON.stringify({ model_id: modelId, dtype, local_files_only: localFilesOnly }),
    }),
  unloadModel: () => requestJson('/models/unload', { method: 'POST' }),
  getInferenceDefaults: () => requestJson('/inference/defaults'),
  tokenizePreview: (prompt, modelId = null) =>
    requestJson('/inference/tokenize', {
      method: 'POST',
      body: JSON.stringify({ prompt, model_id: modelId }),
    }),
  stopGeneration: (sessionId = null) =>
    requestJson('/chat/stop', {
      method: 'POST',
      body: JSON.stringify({ session_id: sessionId }),
    }),
  getLatestSession: () => requestJson('/analysis/latest'),
  clearSessions: () => requestJson('/analysis/sessions', { method: 'DELETE' }),
  getLayerDetail: (sessionId, layerIndex) =>
    requestJson(`/analysis/session/${encodeURIComponent(sessionId)}/layer/${layerIndex}`),
  getAttentionHeatmap: (sessionId, layer = 0, head = 0) =>
    requestJson(`/analysis/session/${encodeURIComponent(sessionId)}/attention?layer=${layer}&head=${head}`),
  getSessionEntities: (sessionId, block = 1) =>
    requestJson(`/analysis/session/${encodeURIComponent(sessionId)}/entities?block=${block}`),
  startEntityJob: (sessionId, requestId, block = 1) =>
    requestJson(`/analysis/session/${encodeURIComponent(sessionId)}/entity-job`, {
      method: 'POST',
      body: JSON.stringify({ request_id: requestId, block }),
    }),
  getEntityJob: (jobId, block = null) =>
    requestJson(
      `/analysis/entity-job/${encodeURIComponent(jobId)}${block !== null ? `?block=${block}` : ''}`
    ),
  cancelEntityJob: (jobId) =>
    requestJson(`/analysis/entity-job/${encodeURIComponent(jobId)}/cancel`, {
      method: 'POST',
    }),
  getWhyThisAnswer: (sessionId) =>
    requestJson(`/analysis/session/${encodeURIComponent(sessionId)}/why-answer`),
  runPerturbation: (sessionId, modifiedPrompt, inferenceConfig) =>
    requestJson('/analysis/perturbation', {
      method: 'POST',
      body: JSON.stringify({
        session_id: sessionId,
        modified_prompt: modifiedPrompt,
        inference_config: inferenceConfig,
      }),
    }),
  runComparison: (prompt, modelIds, inferenceConfig) =>
    requestJson('/comparison/run', {
      method: 'POST',
      body: JSON.stringify({
        prompt,
        model_ids: modelIds,
        inference_config: inferenceConfig,
      }),
    }),
};

/**
 * Stream chat inference via POST + Server-Sent Events parser.
 */
export async function streamChatInference(payload, handlers = {}, abortSignal = null) {
  const response = await fetch(`${API_BASE}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal: abortSignal,
  });

  if (!response.ok) {
    throw new Error(`Stream request failed with HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8');
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const parts = buffer.split('\n\n');
    buffer = parts.pop() || '';

    for (const part of parts) {
      const lines = part.split('\n');
      let eventType = 'message';
      let dataStr = '';
      for (const line of lines) {
        if (line.startsWith('event:')) {
          eventType = line.slice(6).trim();
        } else if (line.startsWith('data:')) {
          dataStr += line.slice(5).trim();
        }
      }
      if (!dataStr) continue;
      try {
        const parsed = JSON.parse(dataStr);
        if (eventType === 'pipeline' && handlers.onPipeline) handlers.onPipeline(parsed);
        else if (eventType === 'init' && handlers.onInit) handlers.onInit(parsed);
        else if (eventType === 'entity_update' && handlers.onEntityUpdate) handlers.onEntityUpdate(parsed);
        else if (eventType === 'reply_reset' && handlers.onReplyReset) handlers.onReplyReset(parsed);
        else if (eventType === 'token' && handlers.onToken) handlers.onToken(parsed);
        else if (eventType === 'final' && handlers.onFinal) handlers.onFinal(parsed);
        else if (eventType === 'error' && handlers.onError) handlers.onError(parsed);
      } catch (e) {
        // Ignore malformed partial chunk
      }
    }
  }
}
