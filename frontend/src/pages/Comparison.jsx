import React from 'react';
import { GitCompare } from 'lucide-react';
import ModelComparison from '../components/ModelComparison';

export default function Comparison({
  models,
  defaultPrompt,
  inferenceConfig,
  onRunComparison,
  comparisonResult,
  isComparing,
  comparisonError,
}) {
  return (
    <div className="page-stack">
      <section className="card">
        <div className="card-header">
          <div className="card-header-left">
            <GitCompare size={16} color="#2563eb" />
            <h2 className="card-title">Multi-Model Behavioral & Distribution Comparison</h2>
          </div>
          <span className="badge badge-blue">Sequential Local Execution</span>
        </div>
        <div className="card-body">
          <ModelComparison
            models={models}
            defaultPrompt={defaultPrompt}
            inferenceConfig={inferenceConfig}
            onRunComparison={onRunComparison}
            comparisonResult={comparisonResult}
            isComparing={isComparing}
            comparisonError={comparisonError}
            compact={false}
          />
        </div>
      </section>
    </div>
  );
}
