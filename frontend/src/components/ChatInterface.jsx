import React, { useState, useRef, useEffect } from 'react';
import { Send, Square, Trash2, Plus, Loader2, AlertCircle } from 'lucide-react';

const SUGGESTED_PROMPTS = [
  'Which is the most famous car in India?',
  'What is the famous street food of Mumbai?',
  'What is the capital of France?',
];

export default function ChatInterface({
  messages,
  isGenerating,
  activeStage,
  modelStatus,
  modelError,
  onSendMessage,
  onStopGeneration,
  onClearConversation,
  onNewConversation,
}) {
  const [input, setInput] = useState('');
  const [inputHint, setInputHint] = useState(null);
  const scrollRef = useRef(null);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, isGenerating]);

  const isModelReady = modelStatus?.status === 'ready';

  const handleSubmit = (e) => {
    e?.preventDefault();
    if (!isModelReady) {
      setInputHint('Load a local model in the left panel before sending a message.');
      return;
    }
    const trimmed = input.trim();
    if (!trimmed) {
      setInputHint('Enter a question before sending.');
      return;
    }
    setInputHint(null);
    setInput('');
    onSendMessage(trimmed);
  };

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSubmit();
    }
  };

  return (
    <section className="chat-card" aria-label="Chat">
      <div className="chat-header">
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <h2 className="chat-header-title">Conversation</h2>
          {isGenerating && (
            <span className="status-inline mono" style={{ fontSize: 12, color: 'var(--accent)' }}>
              <Loader2 size={12} className="spin" />
              <span>{activeStage || 'Tracing…'}</span>
            </span>
          )}
        </div>

        <div className="btn-row">
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setInputHint(null);
              onNewConversation();
            }}
            title="Start a new session and reset the diagram"
          >
            <Plus size={13} />
            <span>New</span>
          </button>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            onClick={() => {
              setInputHint(null);
              onClearConversation();
            }}
            disabled={!isGenerating && messages.length === 0}
            title="Clear messages and reset the diagram"
          >
            <Trash2 size={13} />
            <span>Clear</span>
          </button>
        </div>
      </div>

      <div className="chat-messages" ref={scrollRef}>
        {!isModelReady && (
          <div className="notice-box notice-warn" role="status">
            <AlertCircle size={15} style={{ flexShrink: 0, marginTop: 2 }} />
            <span>
              {modelError
                ? `Backend connection issue: ${modelError}`
                : 'No model loaded. Select a local model on the left and click Load.'}
            </span>
          </div>
        )}

        {messages.length === 0 ? (
          <div className="chat-empty">
            <h3>Ask the local model</h3>
            <p>
              Questions run directly on your offline model. Watch input words, sampled hidden
              activations, and output answer candidates update stage by stage on the right.
            </p>
            <div className="prompt-chips">
              {SUGGESTED_PROMPTS.map((p) => (
                <button
                  key={p}
                  type="button"
                  className="prompt-chip"
                  disabled={!isModelReady}
                  onClick={() => {
                    setInputHint(null);
                    onSendMessage(p);
                  }}
                >
                  {p}
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, idx) => {
            const isActiveBubble = isGenerating && idx === messages.length - 1;
            const pendingText =
              msg.traceMode === 'answer_first'
                ? 'Tracing the answer…'
                : msg.stageText || 'Generating…';
            const selSec =
              typeof msg.timingsMs?.send_to_selected_ms === 'number'
                ? (msg.timingsMs.send_to_selected_ms / 1000).toFixed(2)
                : null;
            const ftSec =
              typeof msg.timingsMs?.send_to_first_token_ms === 'number'
                ? (msg.timingsMs.send_to_first_token_ms / 1000).toFixed(2)
                : null;

            return (
              <div key={idx} className={`msg-row ${msg.role}`}>
                <div className="msg-role-label">
                  {msg.role === 'user' ? 'You' : msg.modelName || 'Model'}
                </div>
                <div className="msg-bubble">
                  {msg.content ||
                    (isActiveBubble ? (
                      <span style={{ color: 'var(--ink-soft)', fontStyle: 'italic' }}>
                        {pendingText}
                      </span>
                    ) : (
                      ''
                    ))}
                </div>
                {msg.role === 'assistant' && msg.verificationStatus === 'mismatch' && (
                  <div
                    className="msg-meta-mono"
                    style={{ color: 'var(--warm)', fontFamily: 'inherit', fontSize: 12 }}
                  >
                    The reply did not name the selected candidate
                  </div>
                )}
                {msg.role === 'assistant' && msg.fallbackNote && (
                  <div
                    className="msg-meta-mono"
                    style={{ color: 'var(--ink-soft)', fontFamily: 'inherit', fontSize: 12 }}
                  >
                    {msg.fallbackNote}
                  </div>
                )}
                {msg.role === 'assistant' && (msg.tokenCount > 0 || selSec || ftSec) && (
                  <div className="msg-meta-mono">
                    {msg.tokenCount > 0 ? `${msg.tokenCount} tokens` : ''}
                    {msg.tokensPerSecond ? ` · ${msg.tokensPerSecond} tok/s` : ''}
                    {selSec ? `${msg.tokenCount > 0 ? ' · ' : ''}Selected ${selSec}s` : ''}
                    {ftSec ? ` · First token ${ftSec}s` : ''}
                  </div>
                )}
              </div>
            );
          })
        )}
      </div>

      <form className="chat-input-area" onSubmit={handleSubmit}>
        {inputHint && (
          <div className="notice-box notice-warn" style={{ marginBottom: 8, padding: '6px 10px' }}>
            <AlertCircle size={13} style={{ flexShrink: 0 }} />
            <span>{inputHint}</span>
          </div>
        )}
        <div className="chat-input-row">
          <textarea
            className="chat-textarea"
            placeholder={
              isModelReady
                ? 'Ask a question (Enter to send, Shift+Enter for newline)'
                : 'Load a local model on the left to start…'
            }
            value={input}
            onChange={(e) => {
              setInput(e.target.value);
              if (inputHint) setInputHint(null);
            }}
            onKeyDown={handleKeyDown}
            disabled={!isModelReady}
            aria-label="Chat message input"
          />
          {isGenerating ? (
            <button
              type="button"
              className="btn btn-danger chat-send-btn"
              onClick={onStopGeneration}
            >
              <Square size={14} />
              <span>Stop</span>
            </button>
          ) : (
            <button
              type="submit"
              className="btn btn-primary chat-send-btn"
              disabled={!isModelReady || isGenerating || !input.trim()}
            >
              <Send size={14} />
              <span>Send</span>
            </button>
          )}
        </div>
        <div className="chat-footer-bar">
          <span>
            {isModelReady
              ? `Offline model: ${modelStatus.current_model_id}`
              : 'Model unloaded'}
          </span>
        </div>
      </form>
    </section>
  );
}
