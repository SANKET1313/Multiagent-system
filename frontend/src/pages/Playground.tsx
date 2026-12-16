import { useState } from 'react';
import { DataTable, DataTableColumn } from '../components/DataTable';
import { TierBadge } from '../components/TierBadge';
import { useAppState } from '../context/AppStateContext';
import {
  PlaygroundRunResult,
  RoutingMode,
  SAMPLE_PROMPTS,
  simulatePlaygroundRun,
} from '../data/autopilotData';

const ROUTING_MODES: RoutingMode[] = [
  'Autopilot (route by tier)',
  'Force Simple tier',
  'Force Moderate tier',
  'Force Complex (baseline)',
  'Cost-first (prefer local/cheapest)',
];

const RECENT_RUN_COLUMNS: DataTableColumn<PlaygroundRunResult>[] = [
  {
    key: 'time',
    header: 'Time',
    cellClassName: 'text-[#999999] tabular-nums text-[13px]',
    render: (row) => <span className="text-[#999999]">{row.time}</span>,
  },
  {
    key: 'prompt',
    header: 'Prompt',
    cellClassName: 'max-w-[300px] truncate text-[14px]',
    render: (row) => (
      <span className="text-[#f2f2f2]" title={row.prompt}>
        {row.prompt}
      </span>
    ),
  },
  {
    key: 'tier',
    header: 'Tier',
    render: (row) => <TierBadge tier={row.tier} />,
  },
  {
    key: 'model',
    header: 'Model',
    cellClassName: 'max-w-[200px] whitespace-normal leading-snug text-[13px]',
    render: (row) => <span className="text-[#d4d4d4]">{row.modelDisplay}</span>,
  },
  {
    key: 'cost',
    header: 'Cost',
    align: 'right',
    cellClassName: 'tabular-nums text-[14px]',
    render: (row) => `$${row.cost.toFixed(5)}`,
  },
  {
    key: 'quality',
    header: 'Quality',
    align: 'right',
    cellClassName: 'tabular-nums text-[14px]',
    render: (row) => row.quality.toFixed(2),
  },
  {
    key: 'result',
    header: 'Result',
    headerClassName: 'pl-4',
    cellClassName: 'pl-4',
    render: (row) => (
      <span
        className={[
          'inline-block px-2.5 py-0.5 rounded-[6px] text-[12px] font-medium',
          row.escalated
            ? 'bg-[#453118] text-[#e59a38]'
            : 'bg-[#153932] text-[#4fc95a]',
        ].join(' ')}
      >
        {row.escalated ? 'Escalated' : 'Accepted'}
      </span>
    ),
  },
];

export function Playground() {
  const { routingConfig, playgroundRuns, addPlaygroundRun } = useAppState();

  const [activeRun, setActiveRun] = useState<PlaygroundRunResult | null>(
    playgroundRuns[0] ?? null
  );
  const [prompt, setPrompt] = useState<string>(
    playgroundRuns[0]?.prompt ?? SAMPLE_PROMPTS[1].prompt
  );
  const [routingMode, setRoutingMode] = useState<RoutingMode>(
    'Autopilot (route by tier)'
  );
  const [qualityFloor, setQualityFloor] = useState<number>(0.8);
  const [includeBaseline, setIncludeBaseline] = useState<boolean>(true);

  const executePrompt = (targetPrompt: string) => {
    const trimmed = targetPrompt.trim();
    if (!trimmed) return;
    const result = simulatePlaygroundRun({
      prompt: trimmed,
      routingMode,
      qualityFloor,
      includeBaseline,
      routingConfig,
    });
    setActiveRun(result);
    addPlaygroundRun(result);
  };

  const handleClear = () => {
    setPrompt('');
  };

  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2]">
        Playground
      </h1>
      <p className="text-[15px] text-[#999999] mt-1 mb-6">
        Send a prompt through the router and see which model handles it, what it costs and whether it needed an escalation.
      </p>

      <div className="grid grid-cols-12 gap-5 mb-5 items-start">
        {/* Left Column */}
        <div className="col-span-6 flex flex-col gap-5">
          <section className="bg-[#2a2a2a] rounded-[16px] p-6">
            <h2 className="text-[17px] font-semibold text-[#f2f2f2] mb-3">
              Prompt
            </h2>

            <label
              htmlFor="playground-prompt"
              className="block text-[13px] text-[#999999] mb-2"
            >
              Message sent to the router
            </label>
            <textarea
              id="playground-prompt"
              rows={5}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter a prompt to test complexity classification, routing, and quality checks..."
              className="w-full bg-[#1f1f1f] border border-[#3a3a3a] rounded-[10px] px-4 py-3 text-[14px] text-[#f2f2f2] placeholder-[#777777] focus:outline-none focus:border-[#2a7de1] resize-y leading-relaxed"
            />

            <div className="grid grid-cols-2 gap-4 mt-4">
              <div className="flex flex-col gap-1.5">
                <label
                  htmlFor="routing-mode-select"
                  className="text-[13px] text-[#999999]"
                >
                  Routing mode
                </label>
                <select
                  id="routing-mode-select"
                  value={routingMode}
                  onChange={(e) => setRoutingMode(e.target.value as RoutingMode)}
                  className="w-full bg-[#1f1f1f] border border-[#3a3a3a] rounded-[9px] px-3 py-2 text-[14px] text-[#f2f2f2] focus:outline-none focus:border-[#2a7de1] cursor-pointer"
                >
                  {ROUTING_MODES.map((mode) => (
                    <option key={mode} value={mode} className="bg-[#1f1f1f]">
                      {mode}
                    </option>
                  ))}
                </select>
              </div>

              <div className="flex flex-col gap-1.5 justify-center">
                <label
                  htmlFor="playground-quality-floor"
                  className="text-[13px] text-[#999999] tabular-nums"
                >
                  Quality floor: {qualityFloor.toFixed(2)}
                </label>
                <input
                  id="playground-quality-floor"
                  type="range"
                  min="0.50"
                  max="0.95"
                  step="0.01"
                  value={qualityFloor}
                  onChange={(e) => setQualityFloor(Number(e.target.value))}
                  className="w-full accent-[#2a7de1] cursor-pointer mt-1"
                />
              </div>
            </div>

            <label className="flex items-center gap-2.5 mt-4 text-[13px] text-[#cccccc] cursor-pointer select-none">
              <input
                type="checkbox"
                checked={includeBaseline}
                onChange={(e) => setIncludeBaseline(e.target.checked)}
                className="w-4 h-4 rounded accent-[#2a7de1] cursor-pointer"
              />
              <span>
                Also price this prompt on the baseline model (claude-sonnet)
              </span>
            </label>

            <div className="flex items-center gap-3 mt-5">
              <button
                type="button"
                disabled={!prompt.trim()}
                onClick={() => executePrompt(prompt)}
                className={[
                  'font-medium text-[14px] px-5 py-2.5 rounded-[10px] transition-colors',
                  prompt.trim()
                    ? 'bg-[#2a7de1] hover:bg-[#226cc7] text-white cursor-pointer'
                    : 'bg-[#363636] text-[#777777] cursor-not-allowed',
                ].join(' ')}
              >
                Run prompt
              </button>

              <button
                type="button"
                onClick={handleClear}
                className="bg-[#383838] hover:bg-[#444444] text-[#f2f2f2] text-[14px] px-5 py-2.5 rounded-[10px] cursor-pointer transition-colors"
              >
                Clear
              </button>
            </div>
          </section>

          <section className="bg-[#2a2a2a] rounded-[16px] p-6">
            <h2 className="text-[17px] font-semibold text-[#f2f2f2] mb-3.5">
              Sample prompts
            </h2>

            <div className="flex flex-col gap-2.5">
              {SAMPLE_PROMPTS.map((sample) => (
                <button
                  key={sample.prompt}
                  type="button"
                  onClick={() => {
                    setPrompt(sample.prompt);
                    executePrompt(sample.prompt);
                  }}
                  className="w-full bg-[#222222] hover:bg-[#323232] border border-[#343434] rounded-[10px] px-4 py-3 flex items-center justify-between gap-3 text-left transition-colors cursor-pointer"
                >
                  <span className="text-[13px] text-[#e0e0e0] leading-snug">
                    {sample.prompt}
                  </span>
                  <TierBadge tier={sample.tier} className="shrink-0" />
                </button>
              ))}
            </div>
          </section>
        </div>

        {/* Right Column */}
        <div className="col-span-6 flex flex-col gap-5">
          <section className="bg-[#2a2a2a] rounded-[16px] p-6">
            <div className="flex items-center justify-between gap-3 mb-4">
              <h2 className="text-[17px] font-semibold text-[#f2f2f2]">
                Routing decision
              </h2>
              {activeRun ? (
                <div className="flex items-center gap-2">
                  <TierBadge tier={activeRun.tier} />
                  <span
                    className={[
                      'inline-block px-2.5 py-0.5 rounded-[6px] text-[12px] font-medium',
                      activeRun.escalated
                        ? 'bg-[#453118] text-[#e59a38]'
                        : 'bg-[#153932] text-[#4fc95a]',
                    ].join(' ')}
                  >
                    {activeRun.escalated ? 'Escalated' : 'Accepted, no escalation'}
                  </span>
                </div>
              ) : null}
            </div>

            {activeRun ? (
              <>
                <div className="grid grid-cols-3 gap-3 mb-5">
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">Model</div>
                    <div className="text-[16px] font-semibold text-[#f2f2f2] truncate">
                      {activeRun.finalModel}
                    </div>
                  </div>
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">Cost</div>
                    <div className="text-[16px] font-semibold text-[#f2f2f2] tabular-nums">
                      ${activeRun.cost.toFixed(5)}
                    </div>
                  </div>
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">
                      Baseline cost
                    </div>
                    <div className="text-[16px] font-semibold text-[#f2f2f2] tabular-nums">
                      {activeRun.baselineCost !== null
                        ? `$${activeRun.baselineCost.toFixed(5)}`
                        : '—'}
                    </div>
                  </div>
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">Saved</div>
                    <div className="text-[16px] font-semibold text-[#4fc95a] tabular-nums">
                      {activeRun.savedPercent !== null
                        ? `${activeRun.savedPercent}%`
                        : '—'}
                    </div>
                  </div>
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">Quality</div>
                    <div className="text-[16px] font-semibold text-[#f2f2f2] tabular-nums">
                      {activeRun.quality.toFixed(2)}
                    </div>
                  </div>
                  <div className="bg-[#222222] rounded-[10px] p-3.5">
                    <div className="text-[12px] text-[#999999] mb-1">Latency</div>
                    <div className="text-[16px] font-semibold text-[#f2f2f2] tabular-nums">
                      {activeRun.latencySeconds.toFixed(1)} s
                    </div>
                  </div>
                </div>

                <div className="flex flex-col gap-3.5">
                  {activeRun.steps.map((s) => (
                    <div
                      key={s.step}
                      className="flex items-start justify-between gap-3"
                    >
                      <div className="flex items-start gap-3">
                        <span className="w-6 h-6 rounded-full bg-[#363636] text-[#d4d4d4] text-[12px] font-medium flex items-center justify-center shrink-0 mt-0.5">
                          {s.step}
                        </span>
                        <div>
                          <div className="text-[14px] font-medium text-[#f2f2f2]">
                            {s.title}
                          </div>
                          <div className="text-[12px] text-[#999999] mt-0.5">
                            {s.detail}
                          </div>
                        </div>
                      </div>
                      <span className="text-[13px] text-[#cccccc] tabular-nums whitespace-nowrap">
                        {s.rightText}
                      </span>
                    </div>
                  ))}
                </div>
              </>
            ) : (
              <p className="text-[14px] text-[#999999]">
                Run a prompt to inspect its routing trace.
              </p>
            )}
          </section>

          <section className="bg-[#2a2a2a] rounded-[16px] p-6">
            <h2 className="text-[17px] font-semibold text-[#f2f2f2] mb-3.5">
              Response
            </h2>

            {activeRun ? (
              <>
                <div className="bg-[#222222] rounded-[12px] p-4 flex flex-col gap-3 text-[13px] text-[#e0e0e0] leading-relaxed">
                  {activeRun.responseParagraphs.map((para, idx) => (
                    <p key={idx} className="m-0">
                      {para}
                    </p>
                  ))}
                </div>
                <div className="text-[12px] text-[#8f8f8f] mt-3 tabular-nums">
                  {activeRun.finalModel}, {activeRun.tokensIn + activeRun.tokensOut}{' '}
                  tokens
                </div>
              </>
            ) : (
              <p className="text-[14px] text-[#999999]">
                No response generated yet.
              </p>
            )}
          </section>
        </div>
      </div>

      <section className="bg-[#2a2a2a] rounded-[16px] p-6">
        <h2 className="text-[17px] font-semibold text-[#f2f2f2] mb-4">
          Recent playground runs
        </h2>

        <DataTable
          columns={RECENT_RUN_COLUMNS}
          data={playgroundRuns}
          keyExtractor={(row) => row.id}
          rowPaddingClassName="py-3.5"
          borderColorClassName="border-[#333333]"
          emptyMessage="No playground runs yet."
          onRowClick={(row) => {
            setPrompt(row.prompt);
            setActiveRun(row);
          }}
        />
      </section>
    </div>
  );
}
