import { useEffect, useMemo, useState } from 'react';
import { TierBadge } from '../components/TierBadge';
import { useAppState } from '../context/AppStateContext';
import {
  ClassifierOption,
  EscalationModelOption,
  MODEL_CATALOG,
  RoutingConfigState,
  TierRuleConfig,
  computeTierSplit,
} from '../data/autopilotData';
import { ModelName, Tier } from '../data/mock';

const TIER_ORDER: Tier[] = ['Simple', 'Moderate', 'Complex'];

const CLASSIFIER_OPTIONS: ClassifierOption[] = [
  'Prompt features plus small model',
  'Prompt features only (rule-based)',
  'ML classifier (Random Forest)',
  'ML classifier (Logistic Regression)',
];

const MODEL_OPTIONS: ModelName[] = MODEL_CATALOG.map((m) => m.model);

interface PolicyToggleProps {
  title: string;
  description: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}

function PolicyToggle({ title, description, checked, onChange }: PolicyToggleProps) {
  return (
    <div className="flex items-start justify-between gap-4">
      <div>
        <div className="text-[14px] font-medium text-[#f2f2f2]">{title}</div>
        <div className="text-[13px] text-[#8f8f8f] mt-0.5 leading-snug">
          {description}
        </div>
      </div>

      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={title}
        onClick={() => onChange(!checked)}
        className={[
          'w-[44px] h-[24px] rounded-full p-[3px] flex items-center transition-colors cursor-pointer shrink-0 mt-0.5',
          checked ? 'bg-[#2a7de1] justify-end' : 'bg-[#444444] justify-start',
        ].join(' ')}
      >
        <span className="w-[18px] h-[18px] rounded-full bg-white shadow-sm block" />
      </button>
    </div>
  );
}

function getModelRoles(
  model: ModelName,
  tierRules: Record<Tier, TierRuleConfig>
): Array<{ label: string; style: string }> {
  const roles: Array<{ label: string; style: string }> = [];

  if (tierRules.Simple.primaryModel === model) {
    roles.push({
      label:
        model === 'claude-sonnet'
          ? 'Simple primary, baseline'
          : 'Simple primary',
      style: 'bg-[#1d344e] text-[#4da1ff]',
    });
  }
  if (tierRules.Moderate.primaryModel === model) {
    roles.push({
      label:
        model === 'claude-sonnet'
          ? 'Moderate primary, baseline'
          : 'Moderate primary',
      style: 'bg-[#45281a] text-[#f37330]',
    });
  }
  if (tierRules.Complex.primaryModel === model) {
    roles.push({
      label:
        model === 'claude-sonnet'
          ? 'Complex primary, baseline'
          : 'Complex primary',
      style: 'bg-[#153932] text-[#00b894]',
    });
  }

  if (roles.length === 0) {
    if (model === 'claude-sonnet') {
      roles.push({
        label: 'Baseline',
        style: 'bg-[#153932] text-[#00b894]',
      });
    } else {
      roles.push({
        label: 'Spare',
        style: 'bg-[#423819] text-[#d6a938]',
      });
    }
  }

  return roles;
}

interface NumericCellInputProps {
  ariaLabel: string;
  value: number;
  min: number;
  max: number;
  step: number;
  decimals: number;
  onCommit: (next: number) => void;
  className: string;
}

function NumericCellInput({
  ariaLabel,
  value,
  min,
  max,
  step,
  decimals,
  onCommit,
  className,
}: NumericCellInputProps) {
  const [text, setText] = useState(value.toFixed(decimals));

  useEffect(() => {
    setText(value.toFixed(decimals));
  }, [value, decimals]);

  return (
    <input
      type="number"
      aria-label={ariaLabel}
      step={step}
      min={min}
      max={max}
      value={text}
      onChange={(e) => {
        const raw = e.target.value;
        setText(raw);
        const parsed = parseFloat(raw);
        if (!Number.isNaN(parsed) && parsed >= min && parsed <= max) {
          onCommit(parsed);
        }
      }}
      onBlur={() => {
        const parsed = parseFloat(text);
        const clamped = Number.isNaN(parsed)
          ? value
          : Math.min(max, Math.max(min, parsed));
        onCommit(clamped);
        setText(clamped.toFixed(decimals));
      }}
      className={className}
    />
  );
}

export function RoutingConfig() {
  const { routingConfig, saveRoutingConfig, currentData } = useAppState();
  const [draft, setDraft] = useState<RoutingConfigState>(routingConfig);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    setDraft(routingConfig);
  }, [routingConfig]);

  const isDirty = useMemo(
    () => JSON.stringify(draft) !== JSON.stringify(routingConfig),
    [draft, routingConfig]
  );

  const baseScenarioSplit = useMemo(
    () => ({
      Simple: currentData.trafficByTier[0]?.percentage ?? 50,
      Moderate: currentData.trafficByTier[1]?.percentage ?? 33,
      Complex: currentData.trafficByTier[2]?.percentage ?? 17,
    }),
    [currentData.trafficByTier]
  );

  const split = useMemo(
    () =>
      computeTierSplit(
        draft.classifier.moderateThreshold,
        draft.classifier.complexThreshold,
        baseScenarioSplit
      ),
    [
      draft.classifier.moderateThreshold,
      draft.classifier.complexThreshold,
      baseScenarioSplit,
    ]
  );

  const updateTierRule = <K extends keyof TierRuleConfig>(
    tier: Tier,
    field: K,
    value: TierRuleConfig[K]
  ) => {
    setSavedNotice(false);
    setDraft((prev) => ({
      ...prev,
      tierRules: {
        ...prev.tierRules,
        [tier]: {
          ...prev.tierRules[tier],
          [field]: value,
        },
      },
    }));
  };

  const handleSave = () => {
    saveRoutingConfig(draft);
    setSavedNotice(true);
  };

  const handleDiscard = () => {
    setDraft(routingConfig);
    setSavedNotice(false);
  };

  return (
    <div className="flex flex-col">
      <div className="flex flex-wrap items-start justify-between gap-4 mb-6">
        <div>
          <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2]">
            Routing config
          </h1>
          <p className="text-[15px] text-[#999999] mt-1">
            Choose which model handles each complexity tier and when a response is sent up to a stronger one.
          </p>
        </div>

        <div className="flex items-center gap-3 pt-1">
          {savedNotice && !isDirty ? (
            <span className="text-[13px] text-[#4fc95a] mr-1">
              Saved
            </span>
          ) : null}

          <button
            type="button"
            disabled={!isDirty}
            onClick={handleDiscard}
            className={[
              'px-4 py-2 rounded-[10px] text-[14px] border transition-colors',
              isDirty
                ? 'bg-[#2a2a2a] hover:bg-[#353535] border-[#3c3c3c] text-[#f2f2f2] cursor-pointer'
                : 'bg-[#242424] border-[#323232] text-[#777777] cursor-not-allowed',
            ].join(' ')}
          >
            Discard changes
          </button>

          <button
            type="button"
            onClick={handleSave}
            className="bg-[#2a7de1] hover:bg-[#226cc7] text-white font-medium text-[14px] px-4 py-2 rounded-[10px] cursor-pointer transition-colors"
          >
            Save routing rules
          </button>
        </div>
      </div>

      <section className="bg-[#2a2a2a] rounded-[16px] p-6 mb-5">
        <h2 className="text-[17px] font-semibold text-[#f2f2f2]">Tier rules</h2>
        <p className="text-[13px] text-[#999999] mt-0.5 mb-5">
          Each request is classified, sent to the primary model, scored, then moved to the escalation model if the score is under the floor.
        </p>

        <div className="w-full overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-[#363636]">
                <th className="pb-3 text-[13px] font-normal text-[#999999]">Tier</th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] text-right pr-5">
                  Share of traffic
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] pr-4">
                  Primary model
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] pr-4">
                  Escalation model
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] pr-4">
                  Quality floor
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] pr-4">
                  Max cost per request
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999]">Status</th>
              </tr>
            </thead>
            <tbody>
              {TIER_ORDER.map((tier) => {
                const rule = draft.tierRules[tier];
                return (
                  <tr
                    key={tier}
                    className="border-b border-[#333333] last:border-b-0"
                  >
                    <td className="py-3.5 pr-4">
                      <TierBadge tier={tier} />
                    </td>
                    <td className="py-3.5 pr-5 text-right text-[14px] text-[#f2f2f2] tabular-nums">
                      {split[tier]}%
                    </td>
                    <td className="py-3.5 pr-4">
                      <select
                        aria-label={`${tier} primary model`}
                        value={rule.primaryModel}
                        onChange={(e) =>
                          updateTierRule(
                            tier,
                            'primaryModel',
                            e.target.value as ModelName
                          )
                        }
                        className="w-full min-w-[155px] bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-2 text-[14px] text-[#f2f2f2] focus:outline-none focus:border-[#2a7de1] cursor-pointer"
                      >
                        {MODEL_OPTIONS.map((m) => (
                          <option key={m} value={m} className="bg-[#1f1f1f]">
                            {m}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td className="py-3.5 pr-4">
                      <select
                        aria-label={`${tier} escalation model`}
                        value={rule.escalationModel}
                        onChange={(e) =>
                          updateTierRule(
                            tier,
                            'escalationModel',
                            e.target.value as EscalationModelOption
                          )
                        }
                        className="w-full min-w-[165px] bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-2 text-[14px] text-[#f2f2f2] focus:outline-none focus:border-[#2a7de1] cursor-pointer"
                      >
                        <option value="None" className="bg-[#1f1f1f]">
                          None (top tier)
                        </option>
                        {MODEL_OPTIONS.map((m) => (
                          <option key={m} value={m} className="bg-[#1f1f1f]">
                            {m}
                          </option>
                        ))}
                      </select>
                    </td>
                    <td className="py-3.5 pr-4">
                      <NumericCellInput
                        ariaLabel={`${tier} quality floor`}
                        step={0.01}
                        min={0.5}
                        max={0.99}
                        decimals={2}
                        value={rule.qualityFloor}
                        onCommit={(val) => updateTierRule(tier, 'qualityFloor', val)}
                        className="w-[82px] bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-2 text-[14px] text-center text-[#f2f2f2] tabular-nums focus:outline-none focus:border-[#2a7de1]"
                      />
                    </td>
                    <td className="py-3.5 pr-4">
                      <div className="inline-flex items-center bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-2 focus-within:border-[#2a7de1]">
                        <span className="text-[14px] text-[#999999] mr-1">$</span>
                        <NumericCellInput
                          ariaLabel={`${tier} max cost per request`}
                          step={0.001}
                          min={0}
                          max={1}
                          decimals={3}
                          value={rule.maxCostPerRequest}
                          onCommit={(val) =>
                            updateTierRule(tier, 'maxCostPerRequest', val)
                          }
                          className="w-[68px] bg-transparent text-[14px] text-[#f2f2f2] tabular-nums focus:outline-none"
                        />
                      </div>
                    </td>
                    <td className="py-3.5">
                      <button
                        type="button"
                        onClick={() => updateTierRule(tier, 'active', !rule.active)}
                        className={[
                          'px-2.5 py-0.5 rounded-[6px] text-[12px] font-medium cursor-pointer transition-colors',
                          rule.active
                            ? 'bg-[#153932] text-[#4fc95a]'
                            : 'bg-[#3a3a3a] text-[#999999]',
                        ].join(' ')}
                      >
                        {rule.active ? 'Active' : 'Paused'}
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      <section className="grid grid-cols-2 gap-5 mb-5">
        <div className="bg-[#2a2a2a] rounded-[16px] p-6 flex flex-col gap-5">
          <h2 className="text-[17px] font-semibold text-[#f2f2f2]">
            Escalation policy
          </h2>

          <PolicyToggle
            title="Escalate when quality is below the floor"
            description="Re-run on the escalation model and keep the better answer"
            checked={draft.escalationPolicy.escalateBelowFloor}
            onChange={(val) => {
              setSavedNotice(false);
              setDraft((prev) => ({
                ...prev,
                escalationPolicy: {
                  ...prev.escalationPolicy,
                  escalateBelowFloor: val,
                },
              }));
            }}
          />

          <PolicyToggle
            title="Retry on provider errors and timeouts"
            description="Fall back to the next model after 8 seconds without a reply"
            checked={draft.escalationPolicy.retryOnErrors}
            onChange={(val) => {
              setSavedNotice(false);
              setDraft((prev) => ({
                ...prev,
                escalationPolicy: {
                  ...prev.escalationPolicy,
                  retryOnErrors: val,
                },
              }));
            }}
          />

          <PolicyToggle
            title="Escalate on low classifier confidence"
            description="When the tier guess is under 0.60, start one tier higher"
            checked={draft.escalationPolicy.escalateLowConfidence}
            onChange={(val) => {
              setSavedNotice(false);
              setDraft((prev) => ({
                ...prev,
                escalationPolicy: {
                  ...prev.escalationPolicy,
                  escalateLowConfidence: val,
                },
              }));
            }}
          />

          <PolicyToggle
            title="Notify me about unresolved escalations"
            description="Flag requests that are still under the floor after escalating"
            checked={draft.escalationPolicy.notifyUnresolved}
            onChange={(val) => {
              setSavedNotice(false);
              setDraft((prev) => ({
                ...prev,
                escalationPolicy: {
                  ...prev.escalationPolicy,
                  notifyUnresolved: val,
                },
              }));
            }}
          />

          <div className="flex items-center justify-between pt-2 border-t border-[#343434]">
            <label
              htmlFor="max-escalation-steps"
              className="text-[14px] font-medium text-[#f2f2f2]"
            >
              Maximum escalation steps
            </label>
            <select
              id="max-escalation-steps"
              value={draft.escalationPolicy.maxEscalationSteps}
              onChange={(e) => {
                setSavedNotice(false);
                setDraft((prev) => ({
                  ...prev,
                  escalationPolicy: {
                    ...prev.escalationPolicy,
                    maxEscalationSteps: Number(e.target.value) as 1 | 2 | 3,
                  },
                }));
              }}
              className="w-[100px] bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-1.5 text-[14px] text-[#f2f2f2] focus:outline-none focus:border-[#2a7de1] cursor-pointer"
            >
              <option value={1} className="bg-[#1f1f1f]">1</option>
              <option value={2} className="bg-[#1f1f1f]">2</option>
              <option value={3} className="bg-[#1f1f1f]">3</option>
            </select>
          </div>
        </div>

        <div className="bg-[#2a2a2a] rounded-[16px] p-6 flex flex-col gap-5">
          <h2 className="text-[17px] font-semibold text-[#f2f2f2]">
            Complexity classifier
          </h2>

          <div className="flex flex-col gap-2">
            <label
              htmlFor="classifier-mode"
              className="text-[13px] text-[#999999]"
            >
              Classifier
            </label>
            <select
              id="classifier-mode"
              value={draft.classifier.mode}
              onChange={(e) => {
                setSavedNotice(false);
                setDraft((prev) => ({
                  ...prev,
                  classifier: {
                    ...prev.classifier,
                    mode: e.target.value as ClassifierOption,
                  },
                }));
              }}
              className="w-full bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3.5 py-2.5 text-[14px] text-[#f2f2f2] focus:outline-none focus:border-[#2a7de1] cursor-pointer"
            >
              {CLASSIFIER_OPTIONS.map((opt) => (
                <option key={opt} value={opt} className="bg-[#1f1f1f]">
                  {opt}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-2">
            <div className="text-[13px] text-[#cccccc] tabular-nums">
              Moderate starts at complexity score:{' '}
              {draft.classifier.moderateThreshold.toFixed(2)}
            </div>
            <input
              type="range"
              aria-label="Moderate starts at complexity score"
              min="0.10"
              max="0.65"
              step="0.01"
              value={draft.classifier.moderateThreshold}
              onChange={(e) => {
                const nextMod = Number(e.target.value);
                setSavedNotice(false);
                setDraft((prev) => ({
                  ...prev,
                  classifier: {
                    ...prev.classifier,
                    moderateThreshold: Math.min(
                      nextMod,
                      Number((prev.classifier.complexThreshold - 0.05).toFixed(2))
                    ),
                  },
                }));
              }}
              className="w-full accent-[#f37330] cursor-pointer"
            />
          </div>

          <div className="flex flex-col gap-2">
            <div className="text-[13px] text-[#cccccc] tabular-nums">
              Complex starts at complexity score:{' '}
              {draft.classifier.complexThreshold.toFixed(2)}
            </div>
            <input
              type="range"
              aria-label="Complex starts at complexity score"
              min="0.40"
              max="0.95"
              step="0.01"
              value={draft.classifier.complexThreshold}
              onChange={(e) => {
                const nextComp = Number(e.target.value);
                setSavedNotice(false);
                setDraft((prev) => ({
                  ...prev,
                  classifier: {
                    ...prev.classifier,
                    complexThreshold: Math.max(
                      nextComp,
                      Number((prev.classifier.moderateThreshold + 0.05).toFixed(2))
                    ),
                  },
                }));
              }}
              className="w-full accent-[#00b894] cursor-pointer"
            />
          </div>

          <div className="flex flex-col gap-2.5 mt-auto pt-2">
            <div className="text-[13px] text-[#999999]">
              Resulting split on the last {currentData.windowDays} days
            </div>
            <div className="w-full h-3 rounded-full overflow-hidden flex bg-[#1f1f1f]">
              <div
                className="h-full bg-[#2a7de1] transition-all duration-200"
                style={{ width: `${split.Simple}%` }}
              />
              <div
                className="h-full bg-[#f37330] transition-all duration-200"
                style={{ width: `${split.Moderate}%` }}
              />
              <div
                className="h-full bg-[#00b894] transition-all duration-200"
                style={{ width: `${split.Complex}%` }}
              />
            </div>
            <div className="flex items-center gap-4 text-[13px] text-[#cccccc] tabular-nums">
              <span>Simple {split.Simple}%</span>
              <span>Moderate {split.Moderate}%</span>
              <span>Complex {split.Complex}%</span>
            </div>
          </div>
        </div>
      </section>

      <section className="bg-[#2a2a2a] rounded-[16px] p-6">
        <h2 className="text-[17px] font-semibold text-[#f2f2f2] mb-4">
          Model catalog
        </h2>

        <div className="w-full overflow-x-auto">
          <table className="w-full border-collapse text-left">
            <thead>
              <tr className="border-b border-[#363636]">
                <th className="pb-3 text-[13px] font-normal text-[#999999]">Model</th>
                <th className="pb-3 text-[13px] font-normal text-[#999999]">Provider</th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] text-right">
                  Input per 1M tokens
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] text-right">
                  Output per 1M tokens
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] text-right">
                  Avg quality
                </th>
                <th className="pb-3 text-[13px] font-normal text-[#999999] pl-6">
                  Role
                </th>
              </tr>
            </thead>
            <tbody>
              {MODEL_CATALOG.map((item) => {
                const roles = getModelRoles(item.model, draft.tierRules);
                return (
                  <tr
                    key={item.model}
                    className="border-b border-[#333333] last:border-b-0"
                  >
                    <td className="py-3.5 text-[14px] text-[#f2f2f2] font-medium">
                      {item.model}
                    </td>
                    <td className="py-3.5 text-[14px] text-[#cccccc]">
                      {item.provider}
                    </td>
                    <td className="py-3.5 text-[14px] text-[#f2f2f2] text-right tabular-nums">
                      ${item.inputPer1M.toFixed(2)}
                    </td>
                    <td className="py-3.5 text-[14px] text-[#f2f2f2] text-right tabular-nums">
                      ${item.outputPer1M.toFixed(2)}
                    </td>
                    <td className="py-3.5 text-[14px] text-[#f2f2f2] text-right tabular-nums">
                      {item.avgQuality.toFixed(2)}
                    </td>
                    <td className="py-3.5 pl-6">
                      <div className="flex flex-wrap items-center gap-2">
                        {roles.map((r) => (
                          <span
                            key={r.label}
                            className={`inline-block px-2.5 py-0.5 rounded-[6px] text-[12px] font-medium ${r.style}`}
                          >
                            {r.label}
                          </span>
                        ))}
                      </div>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
