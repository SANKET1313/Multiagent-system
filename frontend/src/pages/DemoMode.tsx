import { useNavigate } from 'react-router-dom';
import { TierBars } from '../components/TierBars';
import { useAppState } from '../context/AppStateContext';
import { SCENARIOS, ScenarioId } from '../data/mock';

const SCENARIO_ORDER: ScenarioId[] = [
  'balanced',
  'support-bot',
  'code-assistant',
];

export function DemoMode() {
  const navigate = useNavigate();
  const {
    demoEnabled,
    activeScenarioId,
    currentData,
    setDemoEnabled,
    selectScenario,
    runSimulation,
    resetData,
    exitDemoMode,
  } = useAppState();

  const { kpis } = currentData;

  const handleExitDemoMode = () => {
    exitDemoMode();
    navigate('/');
  };

  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2]">
        Demo mode
      </h1>
      <p className="text-[15px] text-[#999999] mt-1 mb-6">
        Explore Autopilot with sample data
      </p>

      <div
        className={[
          'rounded-[16px] px-6 py-4 flex items-center justify-between mb-7 border transition-colors',
          demoEnabled
            ? 'bg-[#1a2534] border-[#26466d]'
            : 'bg-[#262626] border-[#363636]',
        ].join(' ')}
      >
        <div>
          <div className="text-[17px] font-semibold text-[#f2f2f2]">
            {demoEnabled ? 'Demo mode is on' : 'Demo mode is off'}
          </div>
          <div
            className={[
              'text-[14px] mt-0.5',
              demoEnabled ? 'text-[#7f9bb8]' : 'text-[#999999]',
            ].join(' ')}
          >
            {demoEnabled
              ? 'No live model calls are made and nothing is billed.'
              : 'Turn Demo mode on to explore Autopilot with sample data.'}
          </div>
        </div>

        <button
          type="button"
          role="switch"
          aria-checked={demoEnabled}
          aria-label="Toggle demo mode"
          onClick={() => setDemoEnabled(!demoEnabled)}
          className={[
            'w-[54px] h-[30px] rounded-full p-[3px] flex items-center transition-colors cursor-pointer shrink-0',
            demoEnabled
              ? 'bg-[#2a7de1] justify-end'
              : 'bg-[#444444] justify-start',
          ].join(' ')}
        >
          <span className="w-[24px] h-[24px] rounded-full bg-white shadow-sm block" />
        </button>
      </div>

      <section className="mb-6">
        <h2 className="text-[18px] font-semibold text-[#f2f2f2] mb-3.5">
          Choose a scenario
        </h2>

        <div className="grid grid-cols-3 gap-4">
          {SCENARIO_ORDER.map((id) => {
            const scenario = SCENARIOS[id];
            const isSelected = activeScenarioId === id;

            return (
              <button
                key={id}
                type="button"
                onClick={() => selectScenario(id)}
                className={[
                  'bg-[#2a2a2a] rounded-[16px] p-6 text-left cursor-pointer transition-colors min-h-[144px] flex flex-col justify-start',
                  isSelected
                    ? 'border-2 border-[#2a7de1]'
                    : 'border border-[#363636] hover:border-[#4c4c4c]',
                ].join(' ')}
              >
                <div className="text-[18px] font-semibold text-[#f2f2f2] mb-2">
                  {scenario.name}
                </div>
                <p className="text-[14px] leading-[1.45] text-[#999999]">
                  {scenario.description}
                </p>
              </button>
            );
          })}
        </div>
      </section>

      <section className="grid grid-cols-2 gap-4 mb-6">
        <div className="bg-[#2a2a2a] rounded-[16px] p-6">
          <h2 className="text-[18px] font-semibold text-[#f2f2f2] mb-5">
            Traffic mix
          </h2>
          <TierBars
            items={currentData.trafficByTier}
            colored={false}
            trackClassName="bg-[#363636]"
            barHeightClassName="h-2.5"
            gapClassName="gap-5"
          />
        </div>

        <div className="bg-[#2a2a2a] rounded-[16px] p-6">
          <h2 className="text-[18px] font-semibold text-[#f2f2f2] mb-5">
            Sample dataset
          </h2>
          <div className="flex flex-col gap-3.5 text-[15px]">
            <div className="flex items-center justify-between">
              <span className="text-[#999999]">Requests</span>
              <span className="text-[#f2f2f2] tabular-nums">
                {kpis.requests.toLocaleString()}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#999999]">Window</span>
              <span className="text-[#f2f2f2] tabular-nums">
                {currentData.windowDays} days
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#999999]">Actual spend</span>
              <span className="text-[#f2f2f2] tabular-nums">
                ${kpis.actualSpend.toFixed(2)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#999999]">Est. savings</span>
              <span className="text-[#f2f2f2] tabular-nums">
                ${kpis.estSavings.toFixed(2)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-[#999999]">Escalation rate</span>
              <span className="text-[#f2f2f2] tabular-nums">
                {kpis.escalationRate.toFixed(1)}%
              </span>
            </div>
          </div>
        </div>
      </section>

      <div className="flex items-center gap-3">
        <button
          type="button"
          onClick={runSimulation}
          className="bg-[#2a7de1] hover:bg-[#226cc7] text-white font-medium text-[15px] px-5 py-2.5 rounded-[10px] cursor-pointer transition-colors"
        >
          Run simulation
        </button>

        <button
          type="button"
          onClick={resetData}
          className="bg-[#383838] hover:bg-[#444444] text-[#f2f2f2] font-normal text-[15px] px-5 py-2.5 rounded-[10px] cursor-pointer transition-colors"
        >
          Reset data
        </button>

        <button
          type="button"
          onClick={handleExitDemoMode}
          className="bg-[#383838] hover:bg-[#444444] text-[#f2f2f2] font-normal text-[15px] px-5 py-2.5 rounded-[10px] cursor-pointer transition-colors"
        >
          Exit demo mode
        </button>
      </div>
    </div>
  );
}
