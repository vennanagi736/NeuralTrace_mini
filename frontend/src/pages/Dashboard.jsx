import React from 'react';
import ModelConfiguration from '../components/ModelConfiguration';
import InferenceControls from '../components/InferenceControls';
import ChatInterface from '../components/ChatInterface';
import NeuralNetworkVisualization from '../components/NeuralNetworkVisualization';

export default function Dashboard({
  models,
  modelStatus,
  selectedModelId,
  onSelectModel,
  onLoadModel,
  onUnloadModel,
  isModelBusy,
  modelError,
  inferenceConfig,
  onApplyInferenceConfig,
  analysisConfig,
  onChangeAnalysisConfig,
  messages,
  isGenerating,
  activeStage,
  onSendMessage,
  onStopGeneration,
  onClearConversation,
  onNewConversation,
  session,
  layerDetail,
  attentionData,
  selectedAttnLayer,
  onSelectAttnLayer,
  entityState,
  onRetryScoring,
  onNavigateWhyAnswer,
}) {
  const arch = modelStatus?.architecture;

  return (
    <div className="dashboard-grid">
      {/* LEFT COLUMN — UNIFIED LAB PANEL (Model + Settings with thin divider) */}
      <div className="left-panel">
        <div className="left-notebook-panel">
          <ModelConfiguration
            models={models}
            modelStatus={modelStatus}
            selectedModelId={selectedModelId}
            onSelectModel={onSelectModel}
            onLoadModel={onLoadModel}
            onUnloadModel={onUnloadModel}
            isModelBusy={isModelBusy}
            modelError={modelError}
          />

          <InferenceControls
            config={inferenceConfig}
            onApply={onApplyInferenceConfig}
            analysisConfig={analysisConfig}
            onChangeAnalysisConfig={onChangeAnalysisConfig}
          />
        </div>
      </div>

      {/* CENTER COLUMN — STATIONARY CHATBOT */}
      <div className="center-panel">
        <ChatInterface
          messages={messages}
          isGenerating={isGenerating}
          activeStage={activeStage}
          modelStatus={modelStatus}
          modelError={modelError}
          onSendMessage={onSendMessage}
          onStopGeneration={onStopGeneration}
          onClearConversation={onClearConversation}
          onNewConversation={onNewConversation}
        />
      </div>

      {/* RIGHT COLUMN — TRACE DIAGRAM */}
      <div className="right-panel">
        <NeuralNetworkVisualization
          architecture={arch}
          session={session}
          layerDetail={layerDetail}
          selectedLayer={analysisConfig.selected_layer}
          onSelectLayer={(layerIdx) => {
            onChangeAnalysisConfig({ ...analysisConfig, selected_layer: layerIdx });
            if (layerIdx > 0) onSelectAttnLayer(layerIdx - 1);
          }}
          activeStage={activeStage}
          isGenerating={isGenerating}
          attentionData={attentionData}
          selectedAttnLayer={selectedAttnLayer}
          entityState={entityState}
          onRetryScoring={onRetryScoring}
          onNavigateWhyAnswer={onNavigateWhyAnswer}
        />
      </div>
    </div>
  );
}
