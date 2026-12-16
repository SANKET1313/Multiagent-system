import { useEffect, useMemo, useState } from 'react';
import { DataTable, DataTableColumn } from '../components/DataTable';
import { TierBadge } from '../components/TierBadge';
import { useAppState } from '../context/AppStateContext';
import { ModelName, RequestLogEntry, RequestStatus, Tier } from '../data/mock';
import { downloadCsv } from '../utils/csv';

const PAGE_SIZE = 11;

const TIER_OPTIONS: Array<'All' | Tier> = ['All', 'Simple', 'Moderate', 'Complex'];
const MODEL_OPTIONS: Array<'All' | ModelName> = [
  'All',
  'llama3.1:8b',
  'gpt-4o-mini',
  'claude-haiku',
  'claude-sonnet',
];
const STATUS_OPTIONS: Array<'All' | RequestStatus> = ['All', 'Passed', 'Escalated'];

const REQUEST_COLUMNS: DataTableColumn<RequestLogEntry>[] = [
  {
    key: 'time',
    header: 'Time',
    cellClassName: 'text-[#999999] tabular-nums',
    render: (row) => <span className="text-[#999999]">{row.time}</span>,
  },
  {
    key: 'prompt',
    header: 'Prompt',
    cellClassName: 'max-w-[340px] truncate',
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
    render: (row) => <span className="text-[#c2c2c2]">{row.model}</span>,
  },
  {
    key: 'cost',
    header: 'Cost',
    align: 'right',
    cellClassName: 'tabular-nums',
    render: (row) => `$${row.cost.toFixed(4)}`,
  },
  {
    key: 'quality',
    header: 'Quality',
    align: 'right',
    cellClassName: 'tabular-nums',
    render: (row) => row.quality.toFixed(2),
  },
  {
    key: 'status',
    header: 'Status',
    headerClassName: 'pl-4',
    cellClassName: 'pl-4',
    render: (row) => (
      <span
        className={
          row.status === 'Passed' ? 'text-[#4fc95a]' : 'text-[#e59a38]'
        }
      >
        {row.status}
      </span>
    ),
  },
];

interface FilterSelectProps<T extends string> {
  label: string;
  value: T;
  options: readonly T[];
  onChange: (value: T) => void;
}

function FilterSelect<T extends string>({
  label,
  value,
  options,
  onChange,
}: FilterSelectProps<T>) {
  return (
    <div className="relative inline-flex items-center bg-[#2a2a2a] hover:bg-[#313131] border border-[#363636] rounded-[10px] px-3.5 py-2 text-[14px] text-[#f2f2f2] transition-colors shrink-0">
      <span className="pointer-events-none select-none flex items-center gap-1.5 whitespace-nowrap">
        <span>
          {label}: {value}
        </span>
        <span className="text-[11px] text-[#999999]">▾</span>
      </span>
      <select
        aria-label={`Filter by ${label}`}
        value={value}
        onChange={(e) => onChange(e.target.value as T)}
        className="absolute inset-0 w-full h-full opacity-0 cursor-pointer bg-[#2a2a2a] text-[#f2f2f2]"
      >
        {options.map((opt) => (
          <option key={opt} value={opt} className="bg-[#2a2a2a] text-[#f2f2f2]">
            {opt}
          </option>
        ))}
      </select>
    </div>
  );
}

export function RequestLog() {
  const { currentData } = useAppState();
  const [search, setSearch] = useState('');
  const [tierFilter, setTierFilter] = useState<'All' | Tier>('All');
  const [modelFilter, setModelFilter] = useState<'All' | ModelName>('All');
  const [statusFilter, setStatusFilter] = useState<'All' | RequestStatus>('All');
  const [page, setPage] = useState(1);

  const filteredRequests = useMemo(() => {
    const query = search.trim().toLowerCase();
    return currentData.requests.filter((row) => {
      if (tierFilter !== 'All' && row.tier !== tierFilter) return false;
      if (modelFilter !== 'All' && row.model !== modelFilter) return false;
      if (statusFilter !== 'All' && row.status !== statusFilter) return false;
      if (query && !row.prompt.toLowerCase().includes(query)) return false;
      return true;
    });
  }, [currentData.requests, search, tierFilter, modelFilter, statusFilter]);

  const totalPages = Math.max(1, Math.ceil(filteredRequests.length / PAGE_SIZE));

  useEffect(() => {
    setPage(1);
  }, [search, tierFilter, modelFilter, statusFilter, currentData.id]);

  const safePage = Math.min(page, totalPages);
  const startIdx = (safePage - 1) * PAGE_SIZE;
  const pageRows = filteredRequests.slice(startIdx, startIdx + PAGE_SIZE);

  const handleExportCsv = () => {
    downloadCsv(
      `request-log-${currentData.id}.csv`,
      ['Time', 'Prompt', 'Tier', 'Model', 'Cost', 'Quality', 'Status'],
      filteredRequests.map((r) => [
        r.time,
        r.prompt,
        r.tier,
        r.model,
        `$${r.cost.toFixed(4)}`,
        r.quality.toFixed(2),
        r.status,
      ])
    );
  };

  const showingStart = filteredRequests.length === 0 ? 0 : startIdx + 1;
  const showingEnd = Math.min(startIdx + PAGE_SIZE, filteredRequests.length);

  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2]">
        Request log
      </h1>
      <p className="text-[15px] text-[#999999] mt-1 mb-5">
        Every routed request, newest first
      </p>

      <div className="flex items-center gap-3 mb-5">
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search prompts..."
          aria-label="Search prompts"
          className="flex-1 min-w-0 bg-[#2a2a2a] border border-[#363636] rounded-[10px] px-3.5 py-2 text-[14px] text-[#f2f2f2] placeholder-[#888888] focus:outline-none focus:border-[#2a7de1] transition-colors"
        />

        <FilterSelect
          label="Tier"
          value={tierFilter}
          options={TIER_OPTIONS}
          onChange={setTierFilter}
        />

        <FilterSelect
          label="Model"
          value={modelFilter}
          options={MODEL_OPTIONS}
          onChange={setModelFilter}
        />

        <FilterSelect
          label="Status"
          value={statusFilter}
          options={STATUS_OPTIONS}
          onChange={setStatusFilter}
        />

        <button
          type="button"
          onClick={handleExportCsv}
          className="bg-[#2a2a2a] hover:bg-[#333333] border border-[#363636] rounded-[10px] px-4 py-2 text-[14px] text-[#f2f2f2] whitespace-nowrap cursor-pointer transition-colors"
        >
          Export CSV
        </button>
      </div>

      <DataTable
        columns={REQUEST_COLUMNS}
        data={pageRows}
        keyExtractor={(row) => row.id}
        rowPaddingClassName="py-3.5"
        borderColorClassName="border-[#2e2e2e]"
        emptyMessage="No requests match your filters."
      />

      <div className="flex items-center justify-between pt-5 text-[14px] text-[#999999]">
        <div>
          {filteredRequests.length === 0
            ? 'Showing 0 requests'
            : `Showing ${showingStart}–${showingEnd} of ${filteredRequests.length.toLocaleString()} requests`}
        </div>

        <div className="flex items-center gap-5 select-none">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => setPage((p) => Math.max(1, p - 1))}
            className={
              safePage <= 1
                ? 'text-[#555555] cursor-not-allowed'
                : 'text-[#999999] hover:text-[#f2f2f2] cursor-pointer transition-colors'
            }
          >
            ‹ Previous
          </button>

          <span className="text-[#999999] tabular-nums">
            Page {safePage} of {totalPages}
          </span>

          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
            className={
              safePage >= totalPages
                ? 'text-[#555555] cursor-not-allowed'
                : 'text-[#999999] hover:text-[#f2f2f2] cursor-pointer transition-colors'
            }
          >
            Next ›
          </button>
        </div>
      </div>
    </div>
  );
}
