import React from 'react';
import { Workflow } from 'lucide-react';

const STAGES = [
  { id: 'input', label: 'Input', sub: 'Prompt text' },
  { id: 'tokenization', label: 'Tokenization', sub: 'Token IDs' },
  { id: 'embedding', label: 'Embedding', sub: 'Vector lookup' },
  { id: 'transformer', label: 'Transformer', sub: 'Blocks & Attn' },
  { id: 'logits', label: 'Logits', sub: 'Vocab projection' },
  { id: 'sampling', label: 'Sampling', sub: 'Softmax / Top-P' },
  { id: 'output', label: 'Output', sub: 'Token stream' },
];

export default function InferencePipeline({ activeStage, isGenerating, hasCompletedSession }) {
  const activeIdx = STAGES.findIndex((s) => s.id === activeStage);

  return (
    <section className="card">
      <div className="card-header">
        <div className="card-header-left">
          <Workflow size={15} color="#1e3a8a" />
          <h3 className="card-title">A. Inference Pipeline</h3>
        </div>
        <span className={`badge ${isGenerating ? 'badge-blue' : hasCompletedSession ? 'badge-green' : 'badge-neutral'}`}>
          {isGenerating ? 'Executing' : hasCompletedSession ? 'Completed' : 'Idle'}
        </span>
      </div>

      <div className="card-body">
        <div className="pipeline-track">
          {STAGES.map((stage, idx) => {
            let cls = '';
            if (isGenerating) {
              if (idx === activeIdx) cls = 'active';
              else if (idx < activeIdx) cls = 'done';
            } else if (hasCompletedSession) {
              cls = 'done';
            }
            return (
              <div key={stage.id} className={`pipeline-step ${cls}`}>
                <div className="pipeline-step-name">{stage.label}</div>
                <div className="pipeline-step-sub">{stage.sub}</div>
              </div>
            );
          })}
        </div>
      </div>
    </section>
  );
}
