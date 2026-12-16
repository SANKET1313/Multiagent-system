import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  LabelList,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DataTable, DataTableColumn } from '../components/DataTable';
import { KpiCard } from '../components/KpiCard';
import { TierBadge } from '../components/TierBadge';
import { useAppState } from '../context/AppStateContext';
import {
  EscalationEntry,
  getEscalationsOverview,
} from '../data/autopilotData';
import { downloadCsv } from '../utils/csv';

type EscalationFilter = 'all' | 'review' | 'fixed';

const PAGE_SIZE = 7;

export function Escalations() {
  const { currentData, routingConfig } = useAppState();
  const [filter, setFilter] = useState<EscalationFilter>('all');
  const [page, setPage] = useState(1);
  const [resolvedIds, setResolvedIds] = useState<Record<string, boolean>>({});

  const overview = useMemo(
    () => getEscalationsOverview(currentData, routingConfig),
    [currentData, routingConfig]
  );

  const effectiveRows = useMemo(
    () =>
      overview.rows.map((row) =>
        resolvedIds[row.id] ? { ...row, status: 'Fixed' as const } : row
      ),
    [overview.rows, resolvedIds]
  );

  const fixedCount = useMemo(
    () => effectiveRows.filter((r) => r.status === 'Fixed').length,
    [effectiveRows]
  );
  const needsReviewCount = effectiveRows.length - fixedCount;
  const fixedPercent =
    effectiveRows.length > 0
      ? Math.round((fixedCount / effectiveRows.length) * 100)
      : 0;

  const filteredRows = useMemo(() => {
    if (filter === 'review') {
      return effectiveRows.filter((r) => r.status === 'Review');
    }
    if (filter === 'fixed') {
      return effectiveRows.filter((r) => r.status === 'Fixed');
    }
    return effectiveRows;
  }, [effectiveRows, filter]);

  const totalPages = Math.max(1, Math.ceil(filteredRows.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const startIdx = (safePage - 1) * PAGE_SIZE;
  const pageRows = filteredRows.slice(startIdx, startIdx + PAGE_SIZE);

  useEffect(() => {
    setPage(1);
  }, [filter, currentData.id]);

  const toggleResolved = (row: EscalationEntry) => {
    if (row.status === 'Review') {
      setResolvedIds((prev) => ({ ...prev, [row.id]: true }));
    } else if (resolvedIds[row.id]) {
      setResolvedIds((prev) => {
        const next = { ...prev };
        delete next[row.id];
        return next;
      });
    }
  };

  const columns: DataTableColumn<EscalationEntry>[] = [
    {
      key: 'time',
      header: 'Time',
      cellClassName: 'text-[#999999] tabular-nums text-[13px]',
      render: (row) => <span className="text-[#999999]">{row.time}</span>,
    },
    {
      key: 'id',
      header: 'Request',
      cellClassName: 'text-[#999999] font-mono text-[13px]',
      render: (row) => <span className="text-[#999999]">{row.id}</span>,
    },
    {
      key: 'prompt',
      header: 'Prompt',
      cellClassName: 'max-w-[230px] truncate text-[14px]',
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
      key: 'path',
      header: 'Path',
      cellClassName: 'max-w-[165px] whitespace-normal leading-snug text-[13px]',
      render: (row) => <span className="text-[#d4d4d4]">{row.path}</span>,
    },
    {
      key: 'reason',
      header: 'Reason',
      cellClassName: 'max-w-[140px] whitespace-normal leading-snug text-[13px]',
      render: (row) => <span className="text-[#d4d4d4]">{row.reason}</span>,
    },
    {
      key: 'quality',
      header: 'Quality',
      align: 'right',
      cellClassName: 'tabular-nums text-[13px] whitespace-normal leading-snug',
      render: (row) => (
        <span className="text-[#d4d4d4]">
          {row.qualityFrom === null ? 'None' : row.qualityFrom.toFixed(2)} to{' '}
          {row.qualityTo.toFixed(2)}
        </span>
      ),
    },
    {
      key: 'status',
      header: 'Status',
      headerClassName: 'pl-3',
      cellClassName: 'pl-3',
      render: (row) => (
        <button
          type="button"
          onClick={() => toggleResolved(row)}
          title={
            row.status === 'Review'
              ? 'Click to mark as reviewed'
              : resolvedIds[row.id]
              ? 'Click to revert review status'
              : 'Resolved by escalation'
          }
          className={[
            'inline-block px-2.5 py-0.5 rounded-[6px] text-[12px] font-medium transition-colors',
            row.status === 'Fixed'
              ? 'bg-[#153932] text-[#4fc95a]'
              : 'bg-[#453118] text-[#e59a38] hover:bg-[#573d1e] cursor-pointer',
          ].join(' ')}
        >
          {row.status}
        </button>
      ),
    },
  ];

  const handleExportCsv = () => {
    downloadCsv(
      `escalations-${currentData.id}.csv`,
      ['Time', 'Request', 'Prompt', 'Tier', 'Path', 'Reason', 'Quality', 'Status'],
      filteredRows.map((r) => [
        r.time,
        r.id,
        r.prompt,
        r.tier,
        r.path,
        r.reason,
        `${r.qualityFrom === null ? 'None' : r.qualityFrom.toFixed(2)} to ${r.qualityTo.toFixed(2)}`,
        r.status,
      ])
    );
  };

  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2]">
        Escalations
      </h1>
      <p className="text-[15px] text-[#999999] mt-1 mb-6">
        Requests the router sent up to a stronger model, why it did, and which ones still need a human look.
      </p>

      <section
        aria-label="Escalation summary metrics"
        className="grid grid-cols-5 gap-4 mb-6"
      >
        <KpiCard
          label="Escalations"
          value={overview.totalEscalations}
          subtext={`of ${overview.totalRequests.toLocaleString()} requests`}
          subtextColor="text-[#999999]"
          minHeightClassName="min-h-[136px]"
        />
        <KpiCard
          label="Escalation rate"
          value={
            <span>
              {overview.escalationRate.toFixed(1)}
              <span className="font-normal text-[#d4d4d4]">%</span>
            </span>
          }
          subtext="Target is under 8%"
          subtextColor="text-[#999999]"
          minHeightClassName="min-h-[136px]"
        />
        <KpiCard
          label="Fixed by escalating"
          value={fixedCount}
          subtext={`${fixedPercent}% back above the floor`}
          subtextColor="text-[#4fc95a]"
          minHeightClassName="min-h-[136px]"
        />
        <KpiCard
          label="Needs review"
          value={needsReviewCount}
          subtext="Still under the floor"
          subtextColor="text-[#e59a38]"
          minHeightClassName="min-h-[136px]"
        />
        <KpiCard
          label="Extra cost"
          value={`$${overview.extraCost.toFixed(2)}`}
          subtext={`${overview.extraCostPercent}% of the $${overview.totalSpend.toFixed(2)} spend`}
          subtextColor="text-[#999999]"
          minHeightClassName="min-h-[136px]"
        />
      </section>

      <section className="grid grid-cols-12 gap-5 mb-6 items-stretch">
        <div className="col-span-7 bg-[#2a2a2a] rounded-[16px] p-6 flex flex-col">
          <h2 className="text-[17px] font-semibold text-[#f2f2f2] leading-snug">
            Escalations per day
          </h2>
          <p className="text-[13px] text-[#999999] mt-0.5 mb-4">
            Day {currentData.windowDays} is today
          </p>

          <div className="w-full h-[220px] mt-auto">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={overview.dailyCounts}
                margin={{ top: 20, right: 6, left: 6, bottom: 0 }}
              >
                <YAxis hide domain={[0, 'dataMax + 2']} />
                <XAxis
                  dataKey="day"
                  axisLine={false}
                  tickLine={false}
                  tick={{ fill: '#888888', fontSize: 12 }}
                />
                <Tooltip
                  cursor={{ fill: '#333333', opacity: 0.45 }}
                  contentStyle={{
                    backgroundColor: '#222222',
                    border: '1px solid #363636',
                    borderRadius: '10px',
                    color: '#f2f2f2',
                    fontSize: '13px',
                  }}
                  labelFormatter={(day) => `Day ${day}`}
                  formatter={(value: number) => [`${value}`, 'Escalations']}
                />
                <Bar
                  dataKey="count"
                  fill="#e0a42b"
                  radius={[5, 5, 0, 0]}
                  isAnimationActive={false}
                >
                  <LabelList
                    dataKey="count"
                    position="top"
                    fill="#cccccc"
                    fontSize={12}
                  />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="col-span-5 flex flex-col gap-5">
          <div className="bg-[#2a2a2a] rounded-[16px] p-6">
            <h2 className="text-[17px] font-semibold text-[#f2f2f2] leading-snug mb-4">
              Why requests escalated
            </h2>
            <div className="flex flex-col gap-3.5">
              {overview.reasons.map((item) => (
                <div key={item.label} className="flex flex-col gap-1.5">
                  <div className="flex items-center justify-between text-[13px]">
                    <span className="text-[#e0e0e0]">{item.label}</span>
                    <span className="text-[#cccccc] tabular-nums">
                      {item.count} ({item.percentage}%)
                    </span>
                  </div>
                  <div className="w-full h-2 bg-[#1f1f1f] rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#e0a42b] rounded-full transition-all duration-300"
                      style={{ width: `${item.percentage}%` }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="bg-[#2a2a2a] rounded-[16px] p-6 flex-1">
            <h2 className="text-[17px] font-semibold text-[#f2f2f2] leading-snug mb-4">
              Where they went
            </h2>
            <div className="flex flex-col gap-3">
              {overview.whereTheyWent.map((item) => (
                <div
                  key={item.tier}
                  className="flex items-center justify-between text-[14px]"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <TierBadge tier={item.tier} />
                    <span className="text-[#d4d4d4] truncate">
                      {item.description}
                    </span>
                  </div>
                  <span className="text-[#f2f2f2] font-medium tabular-nums ml-3">
                    {item.count}
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="bg-[#2a2a2a] rounded-[16px] p-6">
        <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
          <h2 className="text-[17px] font-semibold text-[#f2f2f2]">
            Recent escalations
          </h2>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => setFilter('all')}
              className={[
                'px-3.5 py-1.5 rounded-[9px] text-[13px] border transition-colors cursor-pointer tabular-nums',
                filter === 'all'
                  ? 'bg-[#3c3c3c] border-[#525252] text-[#f2f2f2] font-medium'
                  : 'bg-[#222222] border-[#363636] text-[#999999] hover:text-[#f2f2f2]',
              ].join(' ')}
            >
              All {effectiveRows.length}
            </button>
            <button
              type="button"
              onClick={() => setFilter('review')}
              className={[
                'px-3.5 py-1.5 rounded-[9px] text-[13px] border transition-colors cursor-pointer tabular-nums',
                filter === 'review'
                  ? 'bg-[#3c3c3c] border-[#525252] text-[#f2f2f2] font-medium'
                  : 'bg-[#222222] border-[#363636] text-[#999999] hover:text-[#f2f2f2]',
              ].join(' ')}
            >
              Needs review {needsReviewCount}
            </button>
            <button
              type="button"
              onClick={() => setFilter('fixed')}
              className={[
                'px-3.5 py-1.5 rounded-[9px] text-[13px] border transition-colors cursor-pointer tabular-nums',
                filter === 'fixed'
                  ? 'bg-[#3c3c3c] border-[#525252] text-[#f2f2f2] font-medium'
                  : 'bg-[#222222] border-[#363636] text-[#999999] hover:text-[#f2f2f2]',
              ].join(' ')}
            >
              Fixed {fixedCount}
            </button>
            <button
              type="button"
              onClick={handleExportCsv}
              className="px-3.5 py-1.5 rounded-[9px] text-[13px] bg-[#222222] hover:bg-[#333333] border border-[#363636] text-[#f2f2f2] transition-colors cursor-pointer"
            >
              Export CSV
            </button>
          </div>
        </div>

        <DataTable
          columns={columns}
          data={pageRows}
          keyExtractor={(row) => row.id}
          rowPaddingClassName="py-3"
          borderColorClassName="border-[#333333]"
          emptyMessage="No escalations match this filter."
        />

        {filteredRows.length > PAGE_SIZE ? (
          <div className="flex items-center justify-between pt-4 mt-2 border-t border-[#333333] text-[13px] text-[#999999]">
            <div>
              Showing {startIdx + 1}–{Math.min(startIdx + PAGE_SIZE, filteredRows.length)} of{' '}
              {filteredRows.length} escalations
            </div>
            <div className="flex items-center gap-4 select-none">
              <button
                type="button"
                disabled={safePage <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className={
                  safePage <= 1
                    ? 'text-[#555555] cursor-not-allowed'
                    : 'text-[#999999] hover:text-[#f2f2f2] cursor-pointer'
                }
              >
                ‹ Previous
              </button>
              <span className="tabular-nums">
                Page {safePage} of {totalPages}
              </span>
              <button
                type="button"
                disabled={safePage >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className={
                  safePage >= totalPages
                    ? 'text-[#555555] cursor-not-allowed'
                    : 'text-[#999999] hover:text-[#f2f2f2] cursor-pointer'
                }
              >
                Next ›
              </button>
            </div>
          </div>
        ) : null}
      </section>
    </div>
  );
}
