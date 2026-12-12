import React, { useState, useEffect } from 'react';
import {
  ResponsiveContainer,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  CartesianGrid,
  Cell,
} from 'recharts';
import { ChevronLeft, ChevronRight } from 'lucide-react';

export default function PredictionGraph({ steps, capabilities }) {
  const [selectedStepIdx, setSelectedStepIdx] = useState(0);

  useEffect(() => {
    setSelectedStepIdx(0);
  }, [steps?.length]);

  if (capabilities && !capabilities.logits) {
    return (
      <div className="notice-box notice-warn">
        <span>
          Next-token logits and probabilities are unavailable from this runtime. Use a local
          PyTorch/Transformers model to inspect step predictions.
        </span>
      </div>
    );
  }

  if (!steps || steps.length === 0) {
    return (
      <div style={{ color: 'var(--ink-soft)', fontSize: 13 }}>
        Send a prompt on the Dashboard to inspect candidate next-token probabilities for each generation step.
      </div>
    );
  }

  const clampedIdx = Math.min(selectedStepIdx, steps.length - 1);
  const currentStep = steps[clampedIdx];

  const candidateData = (currentStep.candidates || []).slice(0, 7).map((c) => ({
    label: (c.token.replace(/\n/g, '↵').replace(/ /g, '·') || '·').slice(0, 12),
    rawToken: c.token,
    probPct: Number((c.probability * 100).toFixed(2)),
    logit: c.logit,
    isSelected: c.token_id === currentStep.selected_token_id,
  }));

  return (
    <div>
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          marginBottom: 10,
          flexWrap: 'wrap',
        }}
      >
        <div className="mono" style={{ fontSize: 12.5, color: 'var(--ink)' }}>
          Step {clampedIdx + 1}: chosen {JSON.stringify(currentStep.selected_token)} · p=
          {(currentStep.selected_probability * 100).toFixed(1)}% · z={currentStep.selected_logit} · H=
          {currentStep.entropy}b
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            style={{ padding: '3px 7px' }}
            disabled={clampedIdx <= 0}
            onClick={() => setSelectedStepIdx((i) => Math.max(0, i - 1))}
            aria-label="Previous generation step"
          >
            <ChevronLeft size={13} />
          </button>
          <select
            className="select-input mono"
            style={{ width: 'auto', padding: '4px 8px', fontSize: 12 }}
            value={clampedIdx}
            onChange={(e) => setSelectedStepIdx(parseInt(e.target.value, 10))}
            aria-label="Generation step selector"
          >
            {steps.map((s, idx) => (
              <option key={idx} value={idx}>
                Step {s.step + 1}: {JSON.stringify(s.selected_token)} ({(s.selected_probability * 100).toFixed(1)}%)
              </option>
            ))}
          </select>
          <button
            type="button"
            className="btn btn-secondary btn-sm"
            style={{ padding: '3px 7px' }}
            disabled={clampedIdx >= steps.length - 1}
            onClick={() => setSelectedStepIdx((i) => Math.min(steps.length - 1, i + 1))}
            aria-label="Next generation step"
          >
            <ChevronRight size={13} />
          </button>
        </div>
      </div>

      <div style={{ width: '100%', height: 190 }}>
        <ResponsiveContainer>
          <BarChart
            data={candidateData}
            layout="vertical"
            margin={{ top: 4, right: 24, left: 6, bottom: 14 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" horizontal={false} />
            <XAxis
              type="number"
              domain={[0, 100]}
              tick={{ fontSize: 10.5, fill: 'var(--ink-soft)' }}
              unit="%"
              label={{
                value: 'Next-token probability (%)',
                position: 'insideBottom',
                offset: -8,
                fontSize: 11,
                fill: 'var(--ink-soft)',
              }}
            />
            <YAxis
              type="category"
              dataKey="label"
              width={78}
              tick={{ fontSize: 11, fill: 'var(--ink)', fontFamily: 'var(--font-mono)' }}
            />
            <Tooltip
              cursor={{ fill: 'var(--paper)' }}
              contentStyle={{
                background: 'var(--surface)',
                border: '1px solid var(--rule)',
                borderRadius: 6,
                fontSize: 12,
              }}
              formatter={(val, _name, props) => [
                `${val}% (logit ${props.payload.logit})${props.payload.isSelected ? ' — Selected' : ''}`,
                `Token ${JSON.stringify(props.payload.rawToken)}`,
              ]}
            />
            <Bar dataKey="probPct" radius={[0, 3, 3, 0]} barSize={15}>
              {candidateData.map((entry, idx) => (
                <Cell
                  key={idx}
                  fill={entry.isSelected ? 'var(--accent)' : 'var(--muted-node)'}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
