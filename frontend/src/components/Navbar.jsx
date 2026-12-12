import React from 'react';

export default function Navbar({ activePage, onNavigate, modelStatus }) {
  const status = modelStatus?.status || 'unloaded';
  const modelId = modelStatus?.current_model_id;
  const shortName = modelId ? modelId.split('/').pop() : 'No model loaded';
  const memGb = modelStatus?.memory?.process_rss_gb;

  const tabs = [
    { id: 'dashboard', label: 'Dashboard' },
    { id: 'how-it-works', label: 'How NeuralTrace Works' },
    { id: 'explorer', label: 'Neural Network Explorer' },
    { id: 'why-answer', label: 'Why This Answer?' },
    { id: 'model-info', label: 'Model Information' },
  ];

  const statusText =
    status === 'ready' ? 'Ready' : status === 'loading' ? 'Loading' : status === 'error' ? 'Error' : 'Unloaded';

  return (
    <header className="navbar">
      <div className="navbar-brand">
        <div className="navbar-title">NeuralTrace</div>
        <div
          className="navbar-subtitle"
          title="See how the model reaches its answer"
        >
          See how the model reaches its answer
        </div>
      </div>

      <nav className="navbar-tabs" aria-label="Primary Navigation">
        {tabs.map((tab) => (
          <button
            key={tab.id}
            type="button"
            className={`nav-tab ${activePage === tab.id ? 'active' : ''}`}
            onClick={() => onNavigate(tab.id)}
          >
            {tab.label}
          </button>
        ))}
      </nav>

      <div className="navbar-status">
        {memGb !== undefined && <span title="Backend Process Memory">{memGb} GB RAM</span>}
        <span className="status-inline" title={`Active model: ${shortName}`}>
          <span className={`status-dot ${status}`} aria-hidden="true" />
          <span>{shortName}</span>
          <span style={{ opacity: 0.78 }}>({statusText})</span>
        </span>
      </div>
    </header>
  );
}
