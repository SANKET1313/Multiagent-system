export type Tier = 'Simple' | 'Moderate' | 'Complex';
export type ModelName = 'llama3.1:8b' | 'gpt-4o-mini' | 'claude-haiku' | 'claude-sonnet';
export type RequestStatus = 'Passed' | 'Escalated';
export type ScenarioId = 'balanced' | 'support-bot' | 'code-assistant';

export interface DailyCostPoint {
  day: number;
  autopilot: number;
  baseline: number;
}

export interface TierDistribution {
  tier: Tier;
  percentage: number;
}

export interface ModelScorecardRow {
  model: ModelName;
  requests: number;
  quality: number;
}

export interface RequestLogEntry {
  id: string;
  time: string;
  prompt: string;
  tier: Tier;
  model: ModelName;
  cost: number;
  quality: number;
  status: RequestStatus;
}

export interface ScenarioData {
  id: ScenarioId;
  name: string;
  description: string;
  windowDays: number;
  kpis: {
    requests: number;
    actualSpend: number;
    estSavings: number;
    savingsPercent: number;
    avgQuality: number;
    escalationRate: number;
  };
  dailyCosts: DailyCostPoint[];
  trafficByTier: TierDistribution[];
  modelScorecard: ModelScorecardRow[];
  requests: RequestLogEntry[];
}

const INITIAL_BALANCED_REQUESTS: RequestLogEntry[] = [
  {
    id: 'req-0001',
    time: '20:41:12',
    prompt: 'Summarize this support ticket',
    tier: 'Simple',
    model: 'llama3.1:8b',
    cost: 0.0,
    quality: 0.91,
    status: 'Passed',
  },
  {
    id: 'req-0002',
    time: '20:40:47',
    prompt: 'Classify email sentiment',
    tier: 'Simple',
    model: 'llama3.1:8b',
    cost: 0.0,
    quality: 0.93,
    status: 'Passed',
  },
  {
    id: 'req-0003',
    time: '20:39:58',
    prompt: 'Draft a refund policy reply',
    tier: 'Moderate',
    model: 'gpt-4o-mini',
    cost: 0.0011,
    quality: 0.86,
    status: 'Passed',
  },
  {
    id: 'req-0004',
    time: '20:38:30',
    prompt: 'Debug a race condition in Go',
    tier: 'Complex',
    model: 'claude-sonnet',
    cost: 0.0142,
    quality: 0.89,
    status: 'Passed',
  },
  {
    id: 'req-0005',
    time: '20:37:05',
    prompt: 'Extract invoice fields to JSON',
    tier: 'Moderate',
    model: 'claude-haiku',
    cost: 0.0019,
    quality: 0.83,
    status: 'Passed',
  },
  {
    id: 'req-0006',
    time: '20:35:51',
    prompt: 'Compare two vendor contracts',
    tier: 'Complex',
    model: 'claude-sonnet',
    cost: 0.0187,
    quality: 0.87,
    status: 'Escalated',
  },
  {
    id: 'req-0007',
    time: '20:34:19',
    prompt: 'Translate greeting to French',
    tier: 'Simple',
    model: 'llama3.1:8b',
    cost: 0.0,
    quality: 0.95,
    status: 'Passed',
  },
  {
    id: 'req-0008',
    time: '20:33:02',
    prompt: 'Write SQL for monthly churn',
    tier: 'Moderate',
    model: 'gpt-4o-mini',
    cost: 0.0014,
    quality: 0.84,
    status: 'Passed',
  },
  {
    id: 'req-0009',
    time: '20:31:44',
    prompt: 'Rewrite paragraph more formally',
    tier: 'Simple',
    model: 'gpt-4o-mini',
    cost: 0.0004,
    quality: 0.88,
    status: 'Passed',
  },
  {
    id: 'req-0010',
    time: '20:30:10',
    prompt: 'Plan a database migration',
    tier: 'Complex',
    model: 'claude-sonnet',
    cost: 0.0163,
    quality: 0.85,
    status: 'Escalated',
  },
  {
    id: 'req-0011',
    time: '20:28:56',
    prompt: 'Tag product reviews by topic',
    tier: 'Moderate',
    model: 'claude-haiku',
    cost: 0.0016,
    quality: 0.81,
    status: 'Passed',
  },
];

const PROMPTS_BY_TIER: Record<Tier, string[]> = {
  Simple: [
    'Summarize this support ticket',
    'Classify email sentiment',
    'Translate greeting to French',
    'Rewrite paragraph more formally',
    'Format phone number to E.164',
    'Extract order ID from message',
    'Fix grammar in customer reply',
    'Detect language of short note',
    'Convert bullet list to CSV',
    'Generate subject line for email',
    'Normalize shipping address text',
    'Categorize inbound lead source',
  ],
  Moderate: [
    'Draft a refund policy reply',
    'Extract invoice fields to JSON',
    'Write SQL for monthly churn',
    'Tag product reviews by topic',
    'Summarize weekly standup notes',
    'Compare pricing tier features',
    'Generate unit tests for parser',
    'Explain API rate limit headers',
    'Draft release notes from commits',
    'Parse webhook payload schema',
    'Create FAQ answer for billing',
    'Refactor helper function cleanly',
  ],
  Complex: [
    'Debug a race condition in Go',
    'Compare two vendor contracts',
    'Plan a database migration',
    'Design multi-region failover plan',
    'Audit OAuth2 token refresh flow',
    'Optimize slow Postgres join query',
    'Review distributed lock strategy',
    'Architect event-driven billing sync',
    'Analyze memory leak in worker pool',
    'Evaluate zero-downtime deploy plan',
  ],
};

function mulberry32(seed: number) {
  let a = seed;
  return function () {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function formatSecondsAsTime(totalSeconds: number): string {
  const wrapped = ((totalSeconds % 86400) + 86400) % 86400;
  const h = Math.floor(wrapped / 3600)
    .toString()
    .padStart(2, '0');
  const m = Math.floor((wrapped % 3600) / 60)
    .toString()
    .padStart(2, '0');
  const s = Math.floor(wrapped % 60)
    .toString()
    .padStart(2, '0');
  return `${h}:${m}:${s}`;
}

function generateRequests(
  count: number,
  seed: number,
  tierWeights: { Simple: number; Moderate: number; Complex: number },
  escalationProbability: number,
  pinnedHead: RequestLogEntry[] = []
): RequestLogEntry[] {
  const rand = mulberry32(seed);
  const rows: RequestLogEntry[] = [...pinnedHead];
  // 20:28:56 = 20*3600 + 28*60 + 56 = 73736
  let currentSec = pinnedHead.length > 0 ? 73736 - 78 : 20 * 3600 + 45 * 60;

  for (let i = pinnedHead.length; i < count; i++) {
    currentSec -= Math.floor(rand() * 95) + 18;
    const rTier = rand();
    let tier: Tier = 'Simple';
    if (rTier >= tierWeights.Simple + tierWeights.Moderate) {
      tier = 'Complex';
    } else if (rTier >= tierWeights.Simple) {
      tier = 'Moderate';
    }

    let model: ModelName;
    let cost: number;
    let baseQuality: number;
    const isEscalated = rand() < escalationProbability;

    if (tier === 'Simple') {
      if (isEscalated) {
        model = 'gpt-4o-mini';
        cost = Number((0.0003 + rand() * 0.0005).toFixed(4));
        baseQuality = 0.85 + rand() * 0.07;
      } else if (rand() < 0.68) {
        model = 'llama3.1:8b';
        cost = 0.0;
        baseQuality = 0.87 + rand() * 0.09;
      } else {
        model = 'gpt-4o-mini';
        cost = Number((0.0002 + rand() * 0.0004).toFixed(4));
        baseQuality = 0.85 + rand() * 0.08;
      }
    } else if (tier === 'Moderate') {
      if (isEscalated) {
        model = 'claude-sonnet';
        cost = Number((0.0075 + rand() * 0.0055).toFixed(4));
        baseQuality = 0.83 + rand() * 0.08;
      } else if (rand() < 0.62) {
        model = 'gpt-4o-mini';
        cost = Number((0.0009 + rand() * 0.0011).toFixed(4));
        baseQuality = 0.82 + rand() * 0.08;
      } else {
        model = 'claude-haiku';
        cost = Number((0.0012 + rand() * 0.0013).toFixed(4));
        baseQuality = 0.79 + rand() * 0.08;
      }
    } else {
      model = 'claude-sonnet';
      cost = Number((0.0115 + rand() * 0.0095).toFixed(4));
      baseQuality = 0.83 + rand() * 0.09;
    }

    const promptList = PROMPTS_BY_TIER[tier];
    const prompt = promptList[Math.floor(rand() * promptList.length)];

    rows.push({
      id: `req-${(i + 1).toString().padStart(4, '0')}`,
      time: formatSecondsAsTime(currentSec),
      prompt,
      tier,
      model,
      cost,
      quality: Number(Math.min(0.98, Math.max(0.75, baseQuality)).toFixed(2)),
      status: isEscalated ? 'Escalated' : 'Passed',
    });
  }

  return rows;
}

export const SCENARIOS: Record<ScenarioId, ScenarioData> = {
  balanced: {
    id: 'balanced',
    name: 'Balanced',
    description: 'Typical mix of simple, moderate and complex requests.',
    windowDays: 14,
    kpis: {
      requests: 1500,
      actualSpend: 3.42,
      estSavings: 17.8,
      savingsPercent: 84,
      avgQuality: 0.87,
      escalationRate: 6.1,
    },
    dailyCosts: [
      { day: 1, autopilot: 0.22, baseline: 1.40 },
      { day: 2, autopilot: 0.27, baseline: 1.60 },
      { day: 3, autopilot: 0.24, baseline: 1.50 },
      { day: 4, autopilot: 0.31, baseline: 1.70 },
      { day: 5, autopilot: 0.26, baseline: 1.50 },
      { day: 6, autopilot: 0.19, baseline: 1.30 },
      { day: 7, autopilot: 0.23, baseline: 1.40 },
      { day: 8, autopilot: 0.28, baseline: 1.60 },
      { day: 9, autopilot: 0.25, baseline: 1.50 },
      { day: 10, autopilot: 0.30, baseline: 1.80 },
      { day: 11, autopilot: 0.21, baseline: 1.40 },
      { day: 12, autopilot: 0.27, baseline: 1.60 },
      { day: 13, autopilot: 0.24, baseline: 1.50 },
      { day: 14, autopilot: 0.25, baseline: 1.50 },
    ],
    trafficByTier: [
      { tier: 'Simple', percentage: 50 },
      { tier: 'Moderate', percentage: 33 },
      { tier: 'Complex', percentage: 17 },
    ],
    modelScorecard: [
      { model: 'llama3.1:8b', requests: 390, quality: 0.90 },
      { model: 'gpt-4o-mini', requests: 640, quality: 0.85 },
      { model: 'claude-haiku', requests: 240, quality: 0.82 },
      { model: 'claude-sonnet', requests: 230, quality: 0.86 },
    ],
    requests: generateRequests(
      1500,
      101,
      { Simple: 0.5, Moderate: 0.33, Complex: 0.17 },
      0.061,
      INITIAL_BALANCED_REQUESTS
    ),
  },
  'support-bot': {
    id: 'support-bot',
    name: 'Support bot',
    description: 'High volume of short, simple questions.',
    windowDays: 14,
    kpis: {
      requests: 2400,
      actualSpend: 2.15,
      estSavings: 31.45,
      savingsPercent: 94,
      avgQuality: 0.90,
      escalationRate: 3.4,
    },
    dailyCosts: [
      { day: 1, autopilot: 0.13, baseline: 2.20 },
      { day: 2, autopilot: 0.16, baseline: 2.45 },
      { day: 3, autopilot: 0.15, baseline: 2.35 },
      { day: 4, autopilot: 0.18, baseline: 2.60 },
      { day: 5, autopilot: 0.15, baseline: 2.40 },
      { day: 6, autopilot: 0.12, baseline: 2.10 },
      { day: 7, autopilot: 0.14, baseline: 2.30 },
      { day: 8, autopilot: 0.17, baseline: 2.55 },
      { day: 9, autopilot: 0.16, baseline: 2.40 },
      { day: 10, autopilot: 0.19, baseline: 2.75 },
      { day: 11, autopilot: 0.14, baseline: 2.25 },
      { day: 12, autopilot: 0.16, baseline: 2.45 },
      { day: 13, autopilot: 0.15, baseline: 2.35 },
      { day: 14, autopilot: 0.15, baseline: 2.45 },
    ],
    trafficByTier: [
      { tier: 'Simple', percentage: 74 },
      { tier: 'Moderate', percentage: 20 },
      { tier: 'Complex', percentage: 6 },
    ],
    modelScorecard: [
      { model: 'llama3.1:8b', requests: 1280, quality: 0.92 },
      { model: 'gpt-4o-mini', requests: 760, quality: 0.88 },
      { model: 'claude-haiku', requests: 215, quality: 0.84 },
      { model: 'claude-sonnet', requests: 145, quality: 0.89 },
    ],
    requests: generateRequests(
      2400,
      202,
      { Simple: 0.74, Moderate: 0.2, Complex: 0.06 },
      0.034
    ),
  },
  'code-assistant': {
    id: 'code-assistant',
    name: 'Code assistant',
    description: 'More complex prompts and more escalations.',
    windowDays: 14,
    kpis: {
      requests: 980,
      actualSpend: 6.84,
      estSavings: 14.16,
      savingsPercent: 67,
      avgQuality: 0.85,
      escalationRate: 11.2,
    },
    dailyCosts: [
      { day: 1, autopilot: 0.44, baseline: 1.35 },
      { day: 2, autopilot: 0.52, baseline: 1.55 },
      { day: 3, autopilot: 0.48, baseline: 1.45 },
      { day: 4, autopilot: 0.56, baseline: 1.68 },
      { day: 5, autopilot: 0.49, baseline: 1.50 },
      { day: 6, autopilot: 0.39, baseline: 1.28 },
      { day: 7, autopilot: 0.46, baseline: 1.42 },
      { day: 8, autopilot: 0.53, baseline: 1.60 },
      { day: 9, autopilot: 0.47, baseline: 1.48 },
      { day: 10, autopilot: 0.58, baseline: 1.74 },
      { day: 11, autopilot: 0.43, baseline: 1.38 },
      { day: 12, autopilot: 0.51, baseline: 1.56 },
      { day: 13, autopilot: 0.48, baseline: 1.49 },
      { day: 14, autopilot: 0.50, baseline: 1.52 },
    ],
    trafficByTier: [
      { tier: 'Simple', percentage: 22 },
      { tier: 'Moderate', percentage: 38 },
      { tier: 'Complex', percentage: 40 },
    ],
    modelScorecard: [
      { model: 'llama3.1:8b', requests: 140, quality: 0.87 },
      { model: 'gpt-4o-mini', requests: 310, quality: 0.84 },
      { model: 'claude-haiku', requests: 155, quality: 0.81 },
      { model: 'claude-sonnet', requests: 375, quality: 0.88 },
    ],
    requests: generateRequests(
      980,
      303,
      { Simple: 0.22, Moderate: 0.38, Complex: 0.4 },
      0.112
    ),
  },
};

export function runScenarioSimulation(
  base: ScenarioData,
  iteration: number
): ScenarioData {
  const rand = mulberry32(400 + iteration * 37 + base.kpis.requests);
  const addedCount = 24;
  const tierWeights = {
    Simple: base.trafficByTier[0].percentage / 100,
    Moderate: base.trafficByTier[1].percentage / 100,
    Complex: base.trafficByTier[2].percentage / 100,
  };
  const newRequests = generateRequests(
    addedCount,
    700 + iteration * 53,
    tierWeights,
    base.kpis.escalationRate / 100
  ).map((req, idx) => ({
    ...req,
    id: `sim-${iteration}-${idx}`,
    time: formatSecondsAsTime(20 * 3600 + 42 * 60 + (addedCount - idx) * 19),
  }));

  const addedSpend = Number(
    newRequests.reduce((acc, r) => acc + r.cost, 0).toFixed(2)
  );
  const addedBaseline = Number((addedCount * 0.014).toFixed(2));
  const nextRequestsCount = base.kpis.requests + addedCount;
  const nextSpend = Number((base.kpis.actualSpend + addedSpend).toFixed(2));
  const nextSavings = Number(
    (base.kpis.estSavings + Math.max(0.08, addedBaseline - addedSpend)).toFixed(2)
  );
  const totalBaseline = nextSpend + nextSavings;
  const nextSavingsPct = Math.round((nextSavings / totalBaseline) * 100);
  const escalationsAdded = newRequests.filter((r) => r.status === 'Escalated').length;
  const prevEscalations = Math.round(
    (base.kpis.escalationRate / 100) * base.kpis.requests
  );
  const nextEscalationRate = Number(
    (((prevEscalations + escalationsAdded) / nextRequestsCount) * 100).toFixed(1)
  );

  const nextDailyCosts = base.dailyCosts.map((pt, index) =>
    index === base.dailyCosts.length - 1
      ? {
          ...pt,
          autopilot: Number((pt.autopilot + addedSpend).toFixed(2)),
          baseline: Number((pt.baseline + addedBaseline * 0.35).toFixed(2)),
        }
      : pt
  );

  const modelAdditions: Record<ModelName, number> = {
    'llama3.1:8b': 0,
    'gpt-4o-mini': 0,
    'claude-haiku': 0,
    'claude-sonnet': 0,
  };
  for (const r of newRequests) {
    modelAdditions[r.model] += 1;
  }

  const nextScorecard = base.modelScorecard.map((row) => ({
    ...row,
    requests: row.requests + modelAdditions[row.model],
    quality: Number(
      Math.min(0.95, Math.max(0.78, row.quality + (rand() - 0.48) * 0.01)).toFixed(2)
    ),
  }));

  return {
    ...base,
    kpis: {
      ...base.kpis,
      requests: nextRequestsCount,
      actualSpend: nextSpend,
      estSavings: nextSavings,
      savingsPercent: nextSavingsPct,
      escalationRate: nextEscalationRate,
    },
    dailyCosts: nextDailyCosts,
    modelScorecard: nextScorecard,
    requests: [...newRequests, ...base.requests],
  };
}
