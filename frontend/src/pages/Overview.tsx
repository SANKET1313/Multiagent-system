import { CostChart } from '../components/CostChart';
import { DataTable, DataTableColumn } from '../components/DataTable';
import { KpiCard } from '../components/KpiCard';
import { TierBars } from '../components/TierBars';
import { useAppState } from '../context/AppStateContext';
import { ModelScorecardRow } from '../data/mock';

const SCORECARD_COLUMNS: DataTableColumn<ModelScorecardRow>[] = [
  {
    key: 'model',
    header: 'Model',
    render: (row) => <span className="text-[#f2f2f2]">{row.model}</span>,
  },
  {
    key: 'requests',
    header: 'Reqs',
    cellClassName: 'tabular-nums',
    render: (row) => row.requests.toLocaleString(),
  },
  {
    key: 'quality',
    header: 'Quality',
    cellClassName: 'tabular-nums',
    render: (row) => row.quality.toFixed(2),
  },
];

export function Overview() {
  const { currentData } = useAppState();
  const { kpis } = currentData;

  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2] mb-6">
        Cost and quality overview
      </h1>

      <section
        aria-label="Key metrics"
        className="grid grid-cols-5 gap-4 mb-9"
      >
        <KpiCard label="Requests" value={kpis.requests.toLocaleString()} />
        <KpiCard
          label="Actual spend"
          value={`$${kpis.actualSpend.toFixed(2)}`}
        />
        <KpiCard
          label="Est. savings"
          value={`$${kpis.estSavings.toFixed(2)}`}
          subtext={`${kpis.savingsPercent}% vs baseline`}
        />
        <KpiCard label="Avg quality" value={kpis.avgQuality.toFixed(2)} />
        <KpiCard
          label="Escalation"
          value={
            <span>
              {kpis.escalationRate.toFixed(1)}
              <span className="font-normal text-[#d4d4d4]">%</span>
            </span>
          }
        />
      </section>

      <section className="grid grid-cols-12 gap-9 items-start">
        <div className="col-span-7">
          <CostChart data={currentData.dailyCosts} />
        </div>

        <div className="col-span-5 flex flex-col gap-9">
          <div>
            <h2 className="text-[18px] font-semibold text-[#f2f2f2] leading-snug mb-4">
              Traffic by tier
            </h2>
            <TierBars items={currentData.trafficByTier} colored gapClassName="gap-5" />
          </div>

          <div>
            <h2 className="text-[18px] font-semibold text-[#f2f2f2] leading-snug mb-3">
              Model scorecard
            </h2>
            <DataTable
              columns={SCORECARD_COLUMNS}
              data={currentData.modelScorecard}
              keyExtractor={(row) => row.model}
              rowPaddingClassName="py-3.5"
              borderColorClassName="border-[#2e2e2e]"
            />
          </div>
        </div>
      </section>
    </div>
  );
}
