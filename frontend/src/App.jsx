import React, { useState, useEffect, useCallback, useRef } from 'react';
import Navbar from './components/Navbar';
import Dashboard from './pages/Dashboard';
import HowItWorks from './pages/HowItWorks';
import NeuralNetworkExplorer from './pages/NeuralNetworkExplorer';
import WhyThisAnswerPage from './pages/WhyThisAnswerPage';
import ModelInformation from './pages/ModelInformation';
import { api, streamChatInference } from './services/api';
import { mergeTokensClient } from './components/NeuralNetworkVisualization';
import {
  createInitialEntityState,
  mergeEntityJobUpdate,
} from './utils/entityStageState';

export default function App() {
  const [activePage, setActivePage] = useState('dashboard');
  const [models, setModels] = useState([]);
  const [modelStatus, setModelStatus] = useState(null);
  const [selectedModelId, setSelectedModelId] = useState('Qwen/Qwen2.5-1.5B-Instruct');
  const [isModelBusy, setIsModelBusy] = useState(false);
  const [modelError, setModelError] = useState(null);

  const [inferenceConfig, setInferenceConfig] = useState({
    temperature: 0.7,
    top_k: 40,
    top_p: 0.9,
    max_new_tokens: 128,
    sampling_strategy: 'sampling',
    seed: null,
  });

  const [analysisConfig, setAnalysisConfig] = useState(() => {
    let savedTrace = 'answer_first';
    let savedSel = 'most_likely';
    try {
      const t = localStorage.getItem('neuraltrace_trace_mode');
      const s = localStorage.getItem('neuraltrace_selection_mode');
      if (t === 'answer_first' || t === 'natural') savedTrace = t;
      if (s === 'most_likely' || s === 'sample') savedSel = s;
    } catch {
      // ignore storage unavailable
    }
    return {
      selected_layer: 1,
      inspect_hidden_states: true,
      inspect_attentions: true,
      inspect_probabilities: true,
      trace_mode: savedTrace,
      selection_mode: savedSel,
    };
  });

  const handleChangeAnalysisConfig = useCallback((nextCfg) => {
    setAnalysisConfig(nextCfg);
    try {
      if (nextCfg.trace_mode) localStorage.setItem('neuraltrace_trace_mode', nextCfg.trace_mode);
      if (nextCfg.selection_mode) localStorage.setItem('neuraltrace_selection_mode', nextCfg.selection_mode);
    } catch {
      // ignore storage unavailable
    }
  }, []);

  const [messages, setMessages] = useState([]);
  const [isGenerating, setIsGenerating] = useState(false);
  const [activeStage, setActiveStage] = useState(null);
  const [session, setSession] = useState(null);
  const [layerDetail, setLayerDetail] = useState(null);

  const [attentionData, setAttentionData] = useState(null);
  const [selectedAttnLayer, setSelectedAttnLayer] = useState(0);
  const [selectedHead, setSelectedHead] = useState(0);

  const [entityState, setEntityState] = useState(() => createInitialEntityState(null));

  const [whyAnswerData, setWhyAnswerData] = useState(null);
  const [isWhyLoading, setIsWhyLoading] = useState(false);
  const [whyError, setWhyError] = useState(null);

  const activeSessionIdRef = useRef(null);
  const activeRequestIdRef = useRef(null);
  const activeJobIdRef = useRef(null);
  const pollTimerRef = useRef(null);
  const abortControllerRef = useRef(null);
  const selectedLayerRef = useRef(analysisConfig.selected_layer);

  useEffect(() => {
    selectedLayerRef.current = analysisConfig.selected_layer;
  }, [analysisConfig.selected_layer]);

  const stopPollingAndCancelJob = useCallback(() => {
    if (pollTimerRef.current) {
      clearTimeout(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    const jid = activeJobIdRef.current;
    activeJobIdRef.current = null;
    if (jid) {
      api.cancelEntityJob(jid).catch(() => {});
    }
  }, []);

  useEffect(() => {
    const handleUnload = () => {
      if (activeJobIdRef.current) {
        navigator.sendBeacon?.(`/api/analysis/entity-job/${encodeURIComponent(activeJobIdRef.current)}/cancel`);
      }
    };
    window.addEventListener('beforeunload', handleUnload);
    return () => {
      window.removeEventListener('beforeunload', handleUnload);
      stopPollingAndCancelJob();
    };
  }, [stopPollingAndCancelJob]);

  const refreshModelsAndStatus = useCallback(async () => {
    try {
      const [mRes, sRes] = await Promise.all([api.listModels(), api.getModelStatus()]);
      setModels(mRes.models || []);
      setModelStatus(sRes);
      setModelError(null);
      if (sRes.current_model_id) {
        setSelectedModelId(sRes.current_model_id);
      } else if (mRes.models?.length > 0) {
        const cached = mRes.models.find((m) => m.is_cached_locally);
        if (cached) setSelectedModelId(cached.id);
      }
    } catch (e) {
      setModelError(`Backend unreachable: ${e.message}`);
    }
  }, []);

  useEffect(() => {
    refreshModelsAndStatus();
  }, [refreshModelsAndStatus]);

  useEffect(() => {
    if (!session?.session_id || isGenerating) return;
    if (session.capabilities?.hidden_states && session.layer_summaries?.length > 0) {
      api
        .getLayerDetail(session.session_id, analysisConfig.selected_layer)
        .then(setLayerDetail)
        .catch(() => setLayerDetail(null));
    }
  }, [session?.session_id, isGenerating, session?.layer_summaries?.length, analysisConfig.selected_layer]);

  // Keep entityState.hidden synchronized when switching Hidden Block (1 -> 14 -> 28)
  useEffect(() => {
    if (!session?.session_id || !entityState?.jobId) return;
    api
      .getEntityJob(entityState.jobId, analysisConfig.selected_layer)
      .then((snap) => {
        setEntityState((prev) => mergeEntityJobUpdate(prev, snap));
      })
      .catch(() => {});
  }, [analysisConfig.selected_layer]);

  useEffect(() => {
    if (!session?.session_id || isGenerating) return;
    if (session.capabilities?.attentions) {
      api
        .getAttentionHeatmap(session.session_id, selectedAttnLayer, selectedHead)
        .then(setAttentionData)
        .catch(() => setAttentionData(null));
    } else {
      setAttentionData(null);
    }
  }, [session?.session_id, isGenerating, session?.capabilities?.attentions, selectedAttnLayer, selectedHead]);

  const fetchWhyAnswer = useCallback(async (sid) => {
    if (!sid) return;
    setIsWhyLoading(true);
    setWhyError(null);
    try {
      const res = await api.getWhyThisAnswer(sid);
      setWhyAnswerData(res);
    } catch (e) {
      setWhyError(e.message);
    } finally {
      setIsWhyLoading(false);
    }
  }, []);

  useEffect(() => {
    if (
      activePage === 'why-answer' &&
      session?.session_id &&
      session?.response &&
      !whyAnswerData &&
      !isWhyLoading &&
      entityState.status !== 'running'
    ) {
      fetchWhyAnswer(session.session_id);
    }
  }, [
    activePage,
    session?.session_id,
    session?.response,
    whyAnswerData,
    isWhyLoading,
    entityState.status,
    fetchWhyAnswer,
  ]);

  const startStagedEntityJob = useCallback(
    async (sessionId, reqId) => {
      stopPollingAndCancelJob();
      setEntityState((prev) =>
        mergeEntityJobUpdate(prev, {
          request_id: reqId,
          stage: 1,
          status: 'running',
          stage_label: 'Identifying answer…',
        })
      );

      try {
        const initialJob = await api.startEntityJob(
          sessionId,
          reqId,
          selectedLayerRef.current
        );
        if (activeRequestIdRef.current !== reqId) return;

        activeJobIdRef.current = initialJob.job_id;
        setEntityState((prev) => mergeEntityJobUpdate(prev, initialJob));

        if (initialJob.status === 'done' || initialJob.status === 'partial_error' || initialJob.status === 'cancelled') {
          activeJobIdRef.current = null;
          return;
        }

        const poll = async () => {
          if (activeRequestIdRef.current !== reqId || !activeJobIdRef.current) return;
          try {
            const snap = await api.getEntityJob(
              activeJobIdRef.current,
              selectedLayerRef.current
            );
            if (activeRequestIdRef.current !== reqId) return;
            setEntityState((prev) => mergeEntityJobUpdate(prev, snap));

            if (snap.status === 'running') {
              pollTimerRef.current = setTimeout(poll, 450);
            } else {
              activeJobIdRef.current = null;
            }
          } catch (err) {
            if (activeRequestIdRef.current !== reqId) return;
            activeJobIdRef.current = null;
            setEntityState((prev) => ({
              ...prev,
              status: 'partial_error',
              error: `Scoring status unavailable: ${err.message}`,
            }));
          }
        };

        pollTimerRef.current = setTimeout(poll, 350);
      } catch (err) {
        if (activeRequestIdRef.current !== reqId) return;
        setEntityState((prev) => ({
          ...prev,
          status: 'partial_error',
          error: `Alternatives unavailable — ${err.message}`,
        }));
      }
    },
    [stopPollingAndCancelJob]
  );

  const handleRetryScoring = useCallback(() => {
    if (!session?.session_id) return;
    const reqId = activeRequestIdRef.current || `retry-${Date.now()}`;
    activeRequestIdRef.current = reqId;
    startStagedEntityJob(session.session_id, reqId);
  }, [session?.session_id, startStagedEntityJob]);

  const handleLoadModel = async (modelId) => {
    setIsModelBusy(true);
    setModelError(null);
    try {
      const status = await api.loadModel(modelId);
      setModelStatus(status);
      await refreshModelsAndStatus();
    } catch (e) {
      setModelError(e.message);
    } finally {
      setIsModelBusy(false);
    }
  };

  const handleUnloadModel = async () => {
    setIsModelBusy(true);
    setModelError(null);
    try {
      const status = await api.unloadModel();
      setModelStatus(status);
      await refreshModelsAndStatus();
    } catch (e) {
      setModelError(e.message);
    } finally {
      setIsModelBusy(false);
    }
  };

  const handleClearAll = async () => {
    abortControllerRef.current?.abort();
    if (activeSessionIdRef.current) {
      api.stopGeneration(activeSessionIdRef.current).catch(() => {});
    }
    stopPollingAndCancelJob();
    activeRequestIdRef.current = null;
    activeSessionIdRef.current = null;
    setIsGenerating(false);
    setActiveStage(null);
    setMessages([]);
    setSession(null);
    setLayerDetail(null);
    setAttentionData(null);
    setEntityState(
      createInitialEntityState(null, analysisConfig.trace_mode, analysisConfig.selection_mode)
    );
    setWhyAnswerData(null);
    setWhyError(null);
    await api.clearSessions().catch(() => {});
  };

  const handleSendMessage = async (prompt) => {
    const cleanPrompt = (prompt || '').trim();
    if (!cleanPrompt) return;

    // Cancel any in-flight stream & background scoring job immediately (request-id guard)
    abortControllerRef.current?.abort();
    if (activeSessionIdRef.current) {
      api.stopGeneration(activeSessionIdRef.current).catch(() => {});
    }
    stopPollingAndCancelJob();

    const newReqId = crypto.randomUUID ? crypto.randomUUID() : `req-${Date.now()}-${Math.random()}`;
    activeRequestIdRef.current = newReqId;

    const currentTraceMode = analysisConfig.trace_mode || 'answer_first';
    const currentSelectionMode = analysisConfig.selection_mode || 'most_likely';

    const historyPayload = messages
      .filter((m) => (m.role === 'user' || m.role === 'assistant') && m.content)
      .map((m) => ({ role: m.role, content: m.content }));

    const assistantLabel = modelStatus?.current_model_id?.split('/').pop() || 'Model';
    setMessages((prev) => [
      ...prev,
      { role: 'user', content: cleanPrompt },
      {
        role: 'assistant',
        content: '',
        modelName: assistantLabel,
        tokenCount: 0,
        tokensPerSecond: null,
        traceMode: currentTraceMode,
        stageText: currentTraceMode === 'answer_first' ? 'Tracing the answer…' : 'Generating…',
        timingsMs: null,
        verificationStatus: null,
        fallbackNote: null,
        selectedEntity: null,
      },
    ]);

    setIsGenerating(true);
    setActiveStage(currentTraceMode === 'answer_first' ? 'Tracing the answer…' : 'input');
    setSession(null);
    setLayerDetail(null);
    setAttentionData(null);
    setEntityState(createInitialEntityState(newReqId, currentTraceMode, currentSelectionMode));
    setWhyAnswerData(null);
    setWhyError(null);

    const newSessionId = crypto.randomUUID ? crypto.randomUUID() : `sess-${Date.now()}`;
    activeSessionIdRef.current = newSessionId;
    abortControllerRef.current = new AbortController();

    const liveSteps = [];

    try {
      await streamChatInference(
        {
          prompt: cleanPrompt,
          history: historyPayload,
          model_id: modelStatus?.current_model_id || selectedModelId,
          inference_config: inferenceConfig,
          analysis_config: analysisConfig,
          session_id: newSessionId,
          request_id: newReqId,
        },
        {
          onPipeline: (evt) => {
            if (activeRequestIdRef.current !== newReqId) return;
            setActiveStage(evt.stage);
          },
          onInit: (initData) => {
            if (activeRequestIdRef.current !== newReqId) return;
            setSession({
              session_id: initData.session_id,
              model_id: initData.model_id,
              provider: initData.provider,
              prompt: cleanPrompt,
              response: '',
              input_tokens: initData.input_tokens || [],
              input_token_ids: initData.input_token_ids || [],
              user_token_span: initData.user_token_span || null,
              embedding_info: initData.embedding_info,
              generation_steps: [],
              layer_summaries: initData.layer_summaries || [],
              capabilities: modelStatus?.capabilities,
              trace_mode: initData.trace_mode || currentTraceMode,
              selection_mode: initData.selection_mode || currentSelectionMode,
            });
            // Stage 0: Input words & sampled hidden neurons appear immediately!
            const merged = mergeTokensClient(
              initData.input_tokens || [],
              initData.user_token_span || null,
              6
            );
            const prefillLayer =
              (initData.layer_summaries || []).find(
                (l) => l.layer_index === selectedLayerRef.current
              ) || (initData.layer_summaries || [])[0];
            setEntityState((prev) =>
              mergeEntityJobUpdate(prev, {
                request_id: newReqId,
                stage: 0,
                status: 'waiting',
                stage_label: currentTraceMode === 'answer_first' ? 'Finding candidates…' : 'Waiting for answer…',
                trace_mode: initData.trace_mode || currentTraceMode,
                selection_mode: initData.selection_mode || currentSelectionMode,
                input_words: merged.words,
                input_words_extra_count: merged.extraCount,
                hidden: prefillLayer
                  ? {
                      block: prefillLayer.layer_index,
                      blocks_total: Math.max(0, (initData.layer_summaries || []).length - 1),
                      dim: prefillLayer.shape?.[prefillLayer.shape.length - 1] || 1536,
                      sampled: prefillLayer.top_dims || [],
                      l2: prefillLayer.l2_norm,
                    }
                  : null,
              })
            );
          },
          onEntityUpdate: (upd) => {
            if (activeRequestIdRef.current !== newReqId) return;
            setEntityState((prev) => mergeEntityJobUpdate(prev, upd));
            if (upd.stage_label) {
              setActiveStage(upd.stage_label);
            }
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === 'assistant') {
                copy[copy.length - 1] = {
                  ...last,
                  stageText: upd.stage_label || last.stageText,
                  selectedEntity: upd.selected || last.selectedEntity,
                  fallbackNote: upd.fallback_note ?? last.fallbackNote,
                  timingsMs: upd.timings_ms
                    ? { ...(last.timingsMs || {}), ...upd.timings_ms }
                    : last.timingsMs,
                  traceMode: upd.trace_mode || last.traceMode,
                };
              }
              return copy;
            });
          },
          onReplyReset: (resetData) => {
            if (activeRequestIdRef.current !== newReqId) return;
            liveSteps.length = 0;
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === 'assistant') {
                copy[copy.length - 1] = {
                  ...last,
                  content: '',
                  tokenCount: 0,
                  stageText: resetData?.reason || 'Regenerating reply…',
                };
              }
              return copy;
            });
          },
          onToken: (tokData) => {
            if (activeRequestIdRef.current !== newReqId) return;
            if (tokData.step_analysis) {
              liveSteps.push(tokData.step_analysis);
            }
            setActiveStage('Writing the reply…');
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === 'assistant') {
                copy[copy.length - 1] = {
                  ...last,
                  content: tokData.full_text,
                  tokenCount: liveSteps.length || tokData.step + 1,
                  stageText: 'Writing the reply…',
                };
              }
              return copy;
            });
            setSession((prev) =>
              prev
                ? {
                    ...prev,
                    response: tokData.full_text,
                    generation_steps: [...liveSteps],
                  }
                : prev
            );
          },
          onFinal: (finalData) => {
            if (activeRequestIdRef.current !== newReqId) return;
            setSession((prev) => ({
              ...finalData,
              user_token_span: finalData.user_token_span || prev?.user_token_span || null,
            }));
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === 'assistant') {
                copy[copy.length - 1] = {
                  ...last,
                  content: finalData.response || last.content,
                  tokenCount: finalData.output_token_ids?.length || last.tokenCount,
                  tokensPerSecond: finalData.metrics?.tokens_per_second ?? null,
                  timingsMs: finalData.timings_ms || last.timingsMs,
                  verificationStatus: finalData.verification_status || null,
                  fallbackNote: finalData.fallback_note ?? last.fallbackNote,
                  selectedEntity: finalData.entity_analysis?.selected_entity || last.selectedEntity,
                  traceMode: finalData.trace_mode || last.traceMode,
                };
              }
              return copy;
            });
            refreshModelsAndStatus();

            if (finalData.entity_analysis) {
              setEntityState((prev) =>
                mergeEntityJobUpdate(prev, {
                  ...finalData.entity_analysis,
                  request_id: newReqId,
                })
              );
            } else if (
              finalData.session_id &&
              finalData.response &&
              (finalData.trace_mode === 'natural' || finalData.needs_post_trace)
            ) {
              startStagedEntityJob(finalData.session_id, newReqId);
            }
          },
          onError: (errData) => {
            if (activeRequestIdRef.current !== newReqId) return;
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              if (last && last.role === 'assistant') {
                copy[copy.length - 1] = {
                  ...last,
                  content: `Error during inference: ${errData.error}`,
                };
              }
              return copy;
            });
          },
        },
        abortControllerRef.current.signal
      );
    } catch (err) {
      if (err.name !== 'AbortError' && activeRequestIdRef.current === newReqId) {
        setMessages((prev) => {
          const copy = [...prev];
          const last = copy[copy.length - 1];
          if (last && last.role === 'assistant') {
            copy[copy.length - 1] = {
              ...last,
              content: last.content || `Inference failed: ${err.message}`,
            };
          }
          return copy;
        });
      }
    } finally {
      if (activeRequestIdRef.current === newReqId) {
        setIsGenerating(false);
        setActiveStage(null);
      }
    }
  };

  const handleStopGeneration = async () => {
    try {
      await api.stopGeneration(activeSessionIdRef.current);
    } catch {
      abortControllerRef.current?.abort();
    }
  };

  return (
    <div className="app-shell">
      <Navbar
        activePage={activePage}
        onNavigate={setActivePage}
        modelStatus={modelStatus}
      />

      <main className="app-main">
        {activePage === 'dashboard' && (
          <Dashboard
            models={models}
            modelStatus={modelStatus}
            selectedModelId={selectedModelId}
            onSelectModel={setSelectedModelId}
            onLoadModel={handleLoadModel}
            onUnloadModel={handleUnloadModel}
            isModelBusy={isModelBusy}
            modelError={modelError}
            inferenceConfig={inferenceConfig}
            onApplyInferenceConfig={setInferenceConfig}
            analysisConfig={analysisConfig}
            onChangeAnalysisConfig={handleChangeAnalysisConfig}
            messages={messages}
            isGenerating={isGenerating}
            activeStage={activeStage}
            onSendMessage={handleSendMessage}
            onStopGeneration={handleStopGeneration}
            onClearConversation={handleClearAll}
            onNewConversation={handleClearAll}
            session={session}
            layerDetail={layerDetail}
            attentionData={attentionData}
            selectedAttnLayer={selectedAttnLayer}
            onSelectAttnLayer={setSelectedAttnLayer}
            entityState={entityState}
            onRetryScoring={handleRetryScoring}
            onNavigateWhyAnswer={() => setActivePage('why-answer')}
          />
        )}

        {activePage === 'how-it-works' && (
          <HowItWorks
            architecture={modelStatus?.architecture}
            session={session}
            entityState={entityState}
            selectedLayer={analysisConfig.selected_layer}
            onSelectLayer={(idx) =>
              handleChangeAnalysisConfig({ ...analysisConfig, selected_layer: idx })
            }
            activeStage={activeStage}
            isGenerating={isGenerating}
          />
        )}

        {activePage === 'explorer' && (
          <NeuralNetworkExplorer
            modelStatus={modelStatus}
            session={session}
            layerDetail={layerDetail}
            selectedLayer={analysisConfig.selected_layer}
            onSelectLayer={(idx) => {
              handleChangeAnalysisConfig({ ...analysisConfig, selected_layer: idx });
              if (idx > 0) setSelectedAttnLayer(idx - 1);
            }}
            attentionData={attentionData}
            selectedAttnLayer={selectedAttnLayer}
            selectedHead={selectedHead}
            onSelectAttnLayer={setSelectedAttnLayer}
            onSelectHead={setSelectedHead}
          />
        )}

        {activePage === 'why-answer' && (
          <WhyThisAnswerPage
            session={session}
            whyAnswerData={whyAnswerData}
            isWhyLoading={isWhyLoading}
            whyError={whyError}
            onRefreshWhyAnswer={() => fetchWhyAnswer(session?.session_id)}
          />
        )}

        {activePage === 'model-info' && (
          <ModelInformation
            models={models}
            modelStatus={modelStatus}
            selectedModelId={selectedModelId}
            onLoadModel={handleLoadModel}
            onUnloadModel={handleUnloadModel}
            isModelBusy={isModelBusy}
            onRefreshModels={refreshModelsAndStatus}
          />
        )}
      </main>
    </div>
  );
}
