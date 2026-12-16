import { ModelName, ScenarioData, ScenarioId, Tier } from './mock';

export interface CatalogModel {
  model: ModelName;
  provider: string;
  inputPer1M: number;
  outputPer1M: number;
  avgQuality: number;
  baseLatencyMs: number;
}

export const MODEL_CATALOG: CatalogModel[] = [
  {
    model: 'llama3.1:8b',
    provider: 'Local (Ollama)',
    inputPer1M: 0.0,
    outputPer1M: 0.0,
    avgQuality: 0.9,
    baseLatencyMs: 420,
  },
  {
    model: 'gpt-4o-mini',
    provider: 'OpenAI',
    inputPer1M: 0.15,
    outputPer1M: 0.6,
    avgQuality: 0.85,
    baseLatencyMs: 1100,
  },
  {
    model: 'claude-haiku',
    provider: 'Anthropic',
    inputPer1M: 0.8,
    outputPer1M: 4.0,
    avgQuality: 0.82,
    baseLatencyMs: 950,
  },
  {
    model: 'claude-sonnet',
    provider: 'Anthropic',
    inputPer1M: 3.0,
    outputPer1M: 15.0,
    avgQuality: 0.86,
    baseLatencyMs: 1700,
  },
];

export type EscalationModelOption = ModelName | 'None';

export interface TierRuleConfig {
  tier: Tier;
  primaryModel: ModelName;
  escalationModel: EscalationModelOption;
  qualityFloor: number;
  maxCostPerRequest: number;
  active: boolean;
}

export type ClassifierOption =
  | 'Prompt features plus small model'
  | 'Prompt features only (rule-based)'
  | 'ML classifier (Random Forest)'
  | 'ML classifier (Logistic Regression)';

export interface RoutingConfigState {
  tierRules: Record<Tier, TierRuleConfig>;
  escalationPolicy: {
    escalateBelowFloor: boolean;
    retryOnErrors: boolean;
    escalateLowConfidence: boolean;
    notifyUnresolved: boolean;
    maxEscalationSteps: 1 | 2 | 3;
  };
  classifier: {
    mode: ClassifierOption;
    moderateThreshold: number;
    complexThreshold: number;
  };
}

export const DEFAULT_ROUTING_CONFIG: RoutingConfigState = {
  tierRules: {
    Simple: {
      tier: 'Simple',
      primaryModel: 'llama3.1:8b',
      escalationModel: 'gpt-4o-mini',
      qualityFloor: 0.8,
      maxCostPerRequest: 0.002,
      active: true,
    },
    Moderate: {
      tier: 'Moderate',
      primaryModel: 'gpt-4o-mini',
      escalationModel: 'claude-sonnet',
      qualityFloor: 0.82,
      maxCostPerRequest: 0.01,
      active: true,
    },
    Complex: {
      tier: 'Complex',
      primaryModel: 'claude-sonnet',
      escalationModel: 'None',
      qualityFloor: 0.85,
      maxCostPerRequest: 0.05,
      active: true,
    },
  },
  escalationPolicy: {
    escalateBelowFloor: true,
    retryOnErrors: true,
    escalateLowConfidence: true,
    notifyUnresolved: false,
    maxEscalationSteps: 1,
  },
  classifier: {
    mode: 'Prompt features plus small model',
    moderateThreshold: 0.35,
    complexThreshold: 0.7,
  },
};

export function computeTierSplit(
  moderateThreshold: number,
  complexThreshold: number,
  baseSplit?: { Simple: number; Moderate: number; Complex: number }
): { Simple: number; Moderate: number; Complex: number } {
  // Anchor so default 0.35 / 0.70 reproduces the active scenario's split exactly,
  // while moving sliders shifts proportions smoothly and sums to 100.
  const base = baseSplit ?? { Simple: 50, Moderate: 33, Complex: 17 };
  const deltaMod = moderateThreshold - 0.35;
  const deltaComp = complexThreshold - 0.7;

  let simple = Math.round(base.Simple + deltaMod * 85);
  let complex = Math.round(base.Complex - deltaComp * 85);
  simple = Math.max(5, Math.min(88, simple));
  complex = Math.max(4, Math.min(85, complex));
  if (simple + complex > 95) {
    const excess = simple + complex - 95;
    simple = Math.max(5, simple - Math.ceil(excess / 2));
    complex = Math.max(4, complex - Math.floor(excess / 2));
  }
  const moderate = 100 - simple - complex;
  return { Simple: simple, Moderate: moderate, Complex: complex };
}

export type EscalationReason =
  | 'Quality below floor'
  | 'Provider timeout'
  | 'Low classifier confidence';

export type EscalationStatus = 'Fixed' | 'Review';

export interface EscalationEntry {
  id: string;
  time: string;
  prompt: string;
  tier: Tier;
  path: string;
  reason: EscalationReason;
  qualityFrom: number | null;
  qualityTo: number;
  status: EscalationStatus;
}

export interface EscalationReasonStat {
  label: string;
  count: number;
  percentage: number;
}

export interface EscalationPathStat {
  tier: Tier;
  description: string;
  count: number;
}

export interface EscalationsOverview {
  totalEscalations: number;
  totalRequests: number;
  escalationRate: number;
  fixedCount: number;
  fixedPercent: number;
  needsReviewCount: number;
  extraCost: number;
  totalSpend: number;
  extraCostPercent: number;
  dailyCounts: { day: number; count: number }[];
  reasons: EscalationReasonStat[];
  whereTheyWent: EscalationPathStat[];
  rows: EscalationEntry[];
}

const PINNED_BALANCED_ESCALATIONS: EscalationEntry[] = [
  {
    id: 'req_7f3a91',
    time: '20:12',
    prompt: 'Translate this contract clause into legal French with preserved liability terms',
    tier: 'Moderate',
    path: 'gpt-4o-mini to claude-sonnet',
    reason: 'Quality below floor',
    qualityFrom: 0.74,
    qualityTo: 0.89,
    status: 'Fixed',
  },
  {
    id: 'req_7f3a64',
    time: '19:58',
    prompt: 'Draft a polite follow-up to a late invoice without sounding confrontational',
    tier: 'Simple',
    path: 'llama3.1:8b to gpt-4o-mini',
    reason: 'Quality below floor',
    qualityFrom: 0.76,
    qualityTo: 0.86,
    status: 'Fixed',
  },
  {
    id: 'req_7f39e0',
    time: '19:41',
    prompt: 'Extract all dates and amounts from this remittance notice into JSON',
    tier: 'Simple',
    path: 'llama3.1:8b to gpt-4o-mini',
    reason: 'Provider timeout',
    qualityFrom: null,
    qualityTo: 0.91,
    status: 'Fixed',
  },
  {
    id: 'req_7f3902',
    time: '18:55',
    prompt: 'Compare two pricing plans and recommend a migration path for enterprise seats',
    tier: 'Moderate',
    path: 'gpt-4o-mini to claude-sonnet',
    reason: 'Quality below floor',
    qualityFrom: 0.79,
    qualityTo: 0.8,
    status: 'Review',
  },
  {
    id: 'req_7f38a7',
    time: '18:20',
    prompt: 'Write a regex that matches ISO-8601 timestamps with optional timezone offsets',
    tier: 'Simple',
    path: 'llama3.1:8b to gpt-4o-mini',
    reason: 'Quality below floor',
    qualityFrom: 0.71,
    qualityTo: 0.88,
    status: 'Fixed',
  },
  {
    id: 'req_7f3855',
    time: '17:46',
    prompt: 'Explain why this unit test fails intermittently under parallel execution',
    tier: 'Moderate',
    path: 'gpt-4o-mini to claude-sonnet',
    reason: 'Low classifier confidence',
    qualityFrom: 0.78,
    qualityTo: 0.9,
    status: 'Fixed',
  },
  {
    id: 'req_7f37c3',
    time: '17:02',
    prompt: 'Summarize this 12-page incident postmortem into three executive takeaways',
    tier: 'Moderate',
    path: 'gpt-4o-mini to claude-sonnet',
    reason: 'Quality below floor',
    qualityFrom: 0.72,
    qualityTo: 0.78,
    status: 'Review',
  },
];

const EXTRA_ESCALATION_PROMPTS: Record<Tier, string[]> = {
  Simple: [
    'Normalize customer shipping addresses from raw form text',
    'Classify support ticket urgency and extract order ID',
    'Rewrite onboarding welcome email with friendlier tone',
    'Convert markdown bullet summary into structured JSON',
    'Translate product return instructions into Spanish',
  ],
  Moderate: [
    'Generate unit tests for webhook signature verification',
    'Summarize weekly engineering release notes cleanly',
    'Write SQL query for 30-day cohort retention breakdown',
    'Compare two vendor SLA clauses for uptime penalties',
    'Explain OAuth2 refresh token rotation edge cases',
  ],
  Complex: [
    'Audit Postgres index lock contention during migration',
  ],
};

function seededRandom(seed: number) {
  let a = seed;
  return () => {
    let t = (a += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildEscalationRows(
  total: number,
  reviewTarget: number,
  simpleTarget: number,
  qualityReasonTarget: number,
  timeoutReasonTarget: number,
  routingConfig: RoutingConfigState,
  scenarioId: ScenarioId
): EscalationEntry[] {
  const simplePath = `${routingConfig.tierRules.Simple.primaryModel} to ${routingConfig.tierRules.Simple.escalationModel === 'None' ? routingConfig.tierRules.Simple.primaryModel : routingConfig.tierRules.Simple.escalationModel}`;
  const modEsc = routingConfig.tierRules.Moderate.escalationModel;
  const moderatePath = `${routingConfig.tierRules.Moderate.primaryModel} to ${modEsc === 'None' ? 'claude-sonnet' : modEsc}`;

  const rows: EscalationEntry[] = [];
  const pinned =
    scenarioId === 'balanced'
      ? PINNED_BALANCED_ESCALATIONS.map((entry) => ({
          ...entry,
          path: entry.tier === 'Simple' ? simplePath : moderatePath,
        }))
      : [];

  rows.push(...pinned);

  let remainingReview = Math.max(0, reviewTarget - pinned.filter((r) => r.status === 'Review').length);
  let remainingSimple = Math.max(0, simpleTarget - pinned.filter((r) => r.tier === 'Simple').length);
  let remainingQuality = Math.max(
    0,
    qualityReasonTarget - pinned.filter((r) => r.reason === 'Quality below floor').length
  );
  let remainingTimeout = Math.max(
    0,
    timeoutReasonTarget - pinned.filter((r) => r.reason === 'Provider timeout').length
  );

  const rand = seededRandom(scenarioId === 'balanced' ? 111 : scenarioId === 'support-bot' ? 222 : 333);
  let minutes = 16 * 60 + 48;

  for (let i = pinned.length; i < total; i++) {
    minutes -= Math.floor(rand() * 19) + 6;
    if (minutes < 0) minutes += 24 * 60;
    const hh = Math.floor(minutes / 60)
      .toString()
      .padStart(2, '0');
    const mm = (minutes % 60).toString().padStart(2, '0');

    const remainingTotal = total - i;
    const tier: Tier =
      remainingSimple > 0 && (remainingSimple >= remainingTotal || rand() < remainingSimple / remainingTotal)
        ? 'Simple'
        : 'Moderate';
    if (tier === 'Simple') remainingSimple -= 1;

    const status: EscalationStatus =
      remainingReview > 0 && (remainingReview >= remainingTotal || rand() < remainingReview / remainingTotal)
        ? 'Review'
        : 'Fixed';
    if (status === 'Review') remainingReview -= 1;

    let reason: EscalationReason = 'Low classifier confidence';
    if (remainingQuality > 0 && rand() < remainingQuality / remainingTotal + 0.15) {
      reason = 'Quality below floor';
      remainingQuality -= 1;
    } else if (remainingTimeout > 0 && rand() < remainingTimeout / remainingTotal + 0.1) {
      reason = 'Provider timeout';
      remainingTimeout -= 1;
    } else if (remainingQuality > 0) {
      reason = 'Quality below floor';
      remainingQuality -= 1;
    } else if (remainingTimeout > 0) {
      reason = 'Provider timeout';
      remainingTimeout -= 1;
    }

    const prompts = EXTRA_ESCALATION_PROMPTS[tier];
    const prompt = prompts[i % prompts.length];
    const hexId = (0x7f3700 - i * 29).toString(16);

    const qualityFrom =
      reason === 'Provider timeout' ? null : Number((0.68 + rand() * 0.11).toFixed(2));
    const qualityTo =
      status === 'Review'
        ? Number((0.74 + rand() * 0.06).toFixed(2))
        : Number((0.84 + rand() * 0.1).toFixed(2));

    rows.push({
      id: `req_${hexId}`,
      time: `${hh}:${mm}`,
      prompt,
      tier,
      path: tier === 'Simple' ? simplePath : moderatePath,
      reason,
      qualityFrom,
      qualityTo,
      status,
    });
  }

  return rows;
}

const BALANCED_DAILY_COUNTS = [6, 7, 5, 8, 6, 5, 9, 7, 6, 8, 7, 5, 6, 6];

export function getEscalationsOverview(
  scenario: ScenarioData,
  routingConfig: RoutingConfigState
): EscalationsOverview {
  const totalRequests = scenario.kpis.requests;
  const totalEscalations = Math.max(
    1,
    Math.round((scenario.kpis.escalationRate / 100) * totalRequests)
  );
  const fixedCount = Math.round(totalEscalations * (83 / 91));
  const needsReviewCount = Math.max(0, totalEscalations - fixedCount);
  const fixedPercent = Math.round((fixedCount / totalEscalations) * 100);

  const totalSpend = scenario.kpis.actualSpend;
  const extraCost = Number((totalEscalations * 0.0067).toFixed(2));
  const extraCostPercent = totalSpend > 0 ? Math.round((extraCost / totalSpend) * 100) : 0;

  let dailyCounts: number[];
  if (scenario.id === 'balanced' && totalEscalations === 91) {
    dailyCounts = BALANCED_DAILY_COUNTS;
  } else {
    const baseSum = BALANCED_DAILY_COUNTS.reduce((a, b) => a + b, 0);
    dailyCounts = BALANCED_DAILY_COUNTS.map((v) =>
      Math.max(1, Math.round((v / baseSum) * totalEscalations))
    );
    const diff = totalEscalations - dailyCounts.reduce((a, b) => a + b, 0);
    dailyCounts[dailyCounts.length - 1] = Math.max(
      1,
      dailyCounts[dailyCounts.length - 1] + diff
    );
  }

  const qualityCount = Math.round(totalEscalations * 0.64);
  const timeoutCount = Math.round(totalEscalations * 0.21);
  const confidenceCount = Math.max(0, totalEscalations - qualityCount - timeoutCount);

  const simpleRatio =
    scenario.id === 'support-bot' ? 0.68 : scenario.id === 'code-assistant' ? 0.34 : 49 / 91;
  const simpleCount = Math.round(totalEscalations * simpleRatio);
  const moderateCount = Math.max(0, totalEscalations - simpleCount);

  const simpleEsc =
    routingConfig.tierRules.Simple.escalationModel === 'None'
      ? 'top tier, no escalation'
      : `to ${routingConfig.tierRules.Simple.escalationModel}`;
  const modEsc =
    routingConfig.tierRules.Moderate.escalationModel === 'None'
      ? 'top tier, no escalation'
      : `to ${routingConfig.tierRules.Moderate.escalationModel}`;
  const compEsc =
    routingConfig.tierRules.Complex.escalationModel === 'None'
      ? 'top tier, no escalation'
      : `to ${routingConfig.tierRules.Complex.escalationModel}`;

  const rows = buildEscalationRows(
    totalEscalations,
    needsReviewCount,
    simpleCount,
    qualityCount,
    timeoutCount,
    routingConfig,
    scenario.id
  );

  return {
    totalEscalations,
    totalRequests,
    escalationRate: Number(((totalEscalations / totalRequests) * 100).toFixed(1)),
    fixedCount,
    fixedPercent,
    needsReviewCount,
    extraCost,
    totalSpend,
    extraCostPercent,
    dailyCounts: dailyCounts.map((count, idx) => ({ day: idx + 1, count })),
    reasons: [
      {
        label: 'Quality below floor',
        count: qualityCount,
        percentage: Math.round((qualityCount / totalEscalations) * 100),
      },
      {
        label: 'Provider error or timeout',
        count: timeoutCount,
        percentage: Math.round((timeoutCount / totalEscalations) * 100),
      },
      {
        label: 'Low classifier confidence',
        count: confidenceCount,
        percentage: Math.max(
          0,
          100 -
            Math.round((qualityCount / totalEscalations) * 100) -
            Math.round((timeoutCount / totalEscalations) * 100)
        ),
      },
    ],
    whereTheyWent: [
      { tier: 'Simple', description: simpleEsc, count: simpleCount },
      { tier: 'Moderate', description: modEsc, count: moderateCount },
      { tier: 'Complex', description: compEsc, count: 0 },
    ],
    rows,
  };
}

export type RoutingMode =
  | 'Autopilot (route by tier)'
  | 'Force Simple tier'
  | 'Force Moderate tier'
  | 'Force Complex (baseline)'
  | 'Cost-first (prefer local/cheapest)';

export interface SamplePromptItem {
  prompt: string;
  tier: Tier;
}

export const SAMPLE_PROMPTS: SamplePromptItem[] = [
  {
    prompt: 'What is the capital of Australia?',
    tier: 'Simple',
  },
  {
    prompt:
      'Summarize the key differences between REST and GraphQL in three bullet points.',
    tier: 'Moderate',
  },
  {
    prompt:
      'Review this SQL migration for lock contention and propose a zero-downtime rollout plan.',
    tier: 'Complex',
  },
];

export interface PlaygroundTraceStep {
  step: number;
  title: string;
  detail: string;
  rightText: string;
}

export interface PlaygroundRunResult {
  id: string;
  time: string;
  prompt: string;
  tier: Tier;
  complexityScore: number;
  modelDisplay: string;
  finalModel: ModelName;
  escalated: boolean;
  cost: number;
  baselineCost: number | null;
  savedPercent: number | null;
  quality: number;
  latencySeconds: number;
  tokensIn: number;
  tokensOut: number;
  steps: PlaygroundTraceStep[];
  responseParagraphs: string[];
}

export const INITIAL_PLAYGROUND_RUNS: PlaygroundRunResult[] = [
  {
    id: 'pg-1',
    time: '20:24',
    prompt:
      'Summarize the key differences between REST and GraphQL in three bullet points.',
    tier: 'Moderate',
    complexityScore: 0.62,
    modelDisplay: 'gpt-4o-mini',
    finalModel: 'gpt-4o-mini',
    escalated: false,
    cost: 0.00011,
    baselineCost: 0.00278,
    savedPercent: 96,
    quality: 0.88,
    latencySeconds: 1.2,
    tokensIn: 31,
    tokensOut: 164,
    steps: [
      {
        step: 1,
        title: 'Classify complexity',
        detail: 'Prompt features plus a small classifier',
        rightText: 'Moderate, 0.62',
      },
      {
        step: 2,
        title: 'Pick model',
        detail: 'Moderate tier routes to gpt-4o-mini first',
        rightText: '14 ms',
      },
      {
        step: 3,
        title: 'Generate',
        detail: '31 tokens in, 164 tokens out',
        rightText: '1.1 s',
      },
      {
        step: 4,
        title: 'Score quality',
        detail: '0.88 is above the 0.80 floor, so no escalation',
        rightText: '0.88',
      },
    ],
    responseParagraphs: [
      '• Data fetching: REST exposes fixed endpoints that return set payloads, while GraphQL lets clients ask a single endpoint for exactly the fields they need.',
      '• Evolution: REST APIs usually add versions such as /v2 as they change, while GraphQL grows a typed schema and deprecates fields in place.',
      '• Caching and tooling: REST works naturally with HTTP caching, while GraphQL needs client-side or persisted-query caching but offers introspection and typed tooling.',
    ],
  },
  {
    id: 'pg-2',
    time: '20:17',
    prompt: 'What is the capital of Australia?',
    tier: 'Simple',
    complexityScore: 0.14,
    modelDisplay: 'llama3.1:8b',
    finalModel: 'llama3.1:8b',
    escalated: false,
    cost: 0.0,
    baselineCost: 0.00072,
    savedPercent: 100,
    quality: 0.94,
    latencySeconds: 0.5,
    tokensIn: 11,
    tokensOut: 42,
    steps: [
      {
        step: 1,
        title: 'Classify complexity',
        detail: 'Prompt features plus a small classifier',
        rightText: 'Simple, 0.14',
      },
      {
        step: 2,
        title: 'Pick model',
        detail: 'Simple tier routes to llama3.1:8b first',
        rightText: '9 ms',
      },
      {
        step: 3,
        title: 'Generate',
        detail: '11 tokens in, 42 tokens out',
        rightText: '0.4 s',
      },
      {
        step: 4,
        title: 'Score quality',
        detail: '0.94 is above the 0.80 floor, so no escalation',
        rightText: '0.94',
      },
    ],
    responseParagraphs: [
      'The capital of Australia is Canberra.',
      'Selected as a compromise between Sydney and Melbourne in 1908, Canberra sits within the Australian Capital Territory and serves as the seat of the federal government.',
    ],
  },
  {
    id: 'pg-3',
    time: '20:09',
    prompt:
      'Review this SQL migration for lock contention and propose a zero-downtime rollout plan.',
    tier: 'Complex',
    complexityScore: 0.89,
    modelDisplay: 'claude-sonnet',
    finalModel: 'claude-sonnet',
    escalated: false,
    cost: 0.0094,
    baselineCost: 0.0094,
    savedPercent: 0,
    quality: 0.91,
    latencySeconds: 2.3,
    tokensIn: 148,
    tokensOut: 412,
    steps: [
      {
        step: 1,
        title: 'Classify complexity',
        detail: 'Prompt features plus a small classifier',
        rightText: 'Complex, 0.89',
      },
      {
        step: 2,
        title: 'Pick model',
        detail: 'Complex tier routes to claude-sonnet first',
        rightText: '16 ms',
      },
      {
        step: 3,
        title: 'Generate',
        detail: '148 tokens in, 412 tokens out',
        rightText: '2.1 s',
      },
      {
        step: 4,
        title: 'Score quality',
        detail: '0.91 is above the 0.80 floor, so no escalation',
        rightText: '0.91',
      },
    ],
    responseParagraphs: [
      '• Lock risk: Avoid `ALTER TABLE ... ADD COLUMN ... NOT NULL DEFAULT` with volatile expressions or unindexed foreign-key validation, which acquires an `ACCESS EXCLUSIVE` lock.',
      '• Expand-and-contract: First add the nullable column and `CREATE INDEX CONCURRENTLY`, backfill in throttled batches, then add a `NOT VALID` check constraint followed by `VALIDATE CONSTRAINT`.',
      '• Rollout guardrails: Set `lock_timeout = \'2s\'` and `statement_timeout = \'10s\'` on migration sessions so blocked DDL fails fast instead of queuing production reads.',
    ],
  },
  {
    id: 'pg-4',
    time: '19:58',
    prompt: 'Draft a polite follow-up to a late invoice.',
    tier: 'Simple',
    complexityScore: 0.28,
    modelDisplay: 'llama3.1:8b, then gpt-4o-mini',
    finalModel: 'gpt-4o-mini',
    escalated: true,
    cost: 0.00006,
    baselineCost: 0.00185,
    savedPercent: 97,
    quality: 0.86,
    latencySeconds: 1.5,
    tokensIn: 22,
    tokensOut: 112,
    steps: [
      {
        step: 1,
        title: 'Classify complexity',
        detail: 'Prompt features plus a small classifier',
        rightText: 'Simple, 0.28',
      },
      {
        step: 2,
        title: 'Pick model',
        detail: 'Simple tier routes to llama3.1:8b first',
        rightText: '11 ms',
      },
      {
        step: 3,
        title: 'Generate (primary)',
        detail: '22 tokens in, 96 tokens out · initial quality 0.74',
        rightText: '0.4 s',
      },
      {
        step: 4,
        title: 'Escalate to gpt-4o-mini',
        detail: '0.74 fell below 0.80 floor; re-ran and improved to 0.86',
        rightText: '0.86',
      },
    ],
    responseParagraphs: [
      'Subject: Friendly reminder regarding Invoice #1042',
      'Hi [Name], I hope your week is going well. I wanted to send a quick note to check on Invoice #1042, which came due on [Date]. If payment is already in progress, please disregard this message—otherwise, let me know if you need another copy or any updated details.',
    ],
  },
];

function computePromptCost(model: ModelName, tokensIn: number, tokensOut: number): number {
  const catalogEntry = MODEL_CATALOG.find((m) => m.model === model) ?? MODEL_CATALOG[1];
  const raw =
    (tokensIn / 1_000_000) * catalogEntry.inputPer1M +
    (tokensOut / 1_000_000) * catalogEntry.outputPer1M;
  return Number(raw.toFixed(5));
}

function estimateComplexityScore(prompt: string): number {
  const lower = prompt.toLowerCase();
  const words = prompt.trim().split(/\s+/).filter(Boolean).length;

  let score = Math.min(0.45, words * 0.015);
  const moderateHints = ['summarize', 'compare', 'difference', 'json', 'extract', 'bullet', 'draft', 'explain', 'sql', 'regex'];
  const complexHints = ['migration', 'lock', 'contention', 'zero-downtime', 'architecture', 'failover', 'race condition', 'distributed', 'security', 'audit', 'refactor'];

  for (const kw of moderateHints) {
    if (lower.includes(kw)) score += 0.14;
  }
  for (const kw of complexHints) {
    if (lower.includes(kw)) score += 0.24;
  }
  if (lower.includes('capital of') || words <= 8) {
    score = Math.min(score, 0.24);
  }
  return Number(Math.min(0.96, Math.max(0.08, score)).toFixed(2));
}

function buildTailoredResponse(prompt: string, tier: Tier): string[] {
  const lower = prompt.toLowerCase();
  if (lower.includes('rest') && lower.includes('graphql')) {
    return INITIAL_PLAYGROUND_RUNS[0].responseParagraphs;
  }
  if (lower.includes('capital of australia')) {
    return INITIAL_PLAYGROUND_RUNS[1].responseParagraphs;
  }
  if (lower.includes('sql migration') || lower.includes('lock contention')) {
    return INITIAL_PLAYGROUND_RUNS[2].responseParagraphs;
  }
  if (lower.includes('invoice')) {
    return INITIAL_PLAYGROUND_RUNS[3].responseParagraphs;
  }

  if (tier === 'Simple') {
    return [
      `Direct response for: "${prompt.trim()}"`,
      'Handled cleanly at the lowest tier with deterministic feature checks passing above the quality floor.',
    ];
  }
  if (tier === 'Moderate') {
    return [
      `• Key summary: Structured response generated for "${prompt.trim().slice(0, 72)}${prompt.trim().length > 72 ? '...' : ''}".`,
      '• Efficiency: Balanced model tier met formatting and completeness constraints without escalating to the frontier baseline.',
      '• Verification: Quality score exceeded the configured floor.',
    ];
  }
  return [
    `• Deep analysis: Evaluated constraints, edge cases, and failure modes for "${prompt.trim().slice(0, 72)}${prompt.trim().length > 72 ? '...' : ''}".`,
    '• Recommendation: Apply staged rollout guardrails, explicit timeouts, and automated verification checks before promoting changes.',
    '• Observability: Track latency, token cost, and post-change quality metrics in the request log.',
  ];
}

export function simulatePlaygroundRun(params: {
  prompt: string;
  routingMode: RoutingMode;
  qualityFloor: number;
  includeBaseline: boolean;
  routingConfig: RoutingConfigState;
}): PlaygroundRunResult {
  const { prompt, routingMode, qualityFloor, includeBaseline, routingConfig } = params;
  const trimmed = prompt.trim();
  const complexityScore = estimateComplexityScore(trimmed);

  let tier: Tier;
  if (routingMode === 'Force Simple tier') {
    tier = 'Simple';
  } else if (routingMode === 'Force Moderate tier') {
    tier = 'Moderate';
  } else if (routingMode === 'Force Complex (baseline)') {
    tier = 'Complex';
  } else if (complexityScore >= routingConfig.classifier.complexThreshold) {
    tier = 'Complex';
  } else if (complexityScore >= routingConfig.classifier.moderateThreshold) {
    tier = 'Moderate';
  } else {
    tier = 'Simple';
  }

  const rule = routingConfig.tierRules[tier];
  let primaryModel: ModelName =
    routingMode === 'Cost-first (prefer local/cheapest)'
      ? 'llama3.1:8b'
      : rule.primaryModel;

  if (routingMode === 'Force Complex (baseline)') {
    primaryModel = 'claude-sonnet';
  }

  const tokensIn = Math.max(8, Math.round(trimmed.split(/\s+/).length * 1.45) + 12);
  const tokensOut = tier === 'Simple' ? 56 : tier === 'Moderate' ? 164 : 340;

  const primaryCatalog = MODEL_CATALOG.find((m) => m.model === primaryModel) ?? MODEL_CATALOG[1];
  const rawInitialQuality =
    tier === 'Complex' && primaryModel === 'llama3.1:8b'
      ? 0.72
      : tier === 'Moderate' && primaryModel === 'llama3.1:8b'
      ? 0.76
      : primaryCatalog.avgQuality + (complexityScore > 0.5 ? 0.03 : 0.04);

  const initialQuality = Number(Math.min(0.95, Math.max(0.68, rawInitialQuality)).toFixed(2));
  const escalationModel = rule.escalationModel;
  const canEscalate =
    routingConfig.escalationPolicy.escalateBelowFloor &&
    escalationModel !== 'None' &&
    escalationModel !== primaryModel &&
    routingMode !== 'Force Complex (baseline)';

  const shouldEscalate = canEscalate && initialQuality < qualityFloor;
  const finalModel: ModelName = shouldEscalate ? (escalationModel as ModelName) : primaryModel;
  const finalCatalog = MODEL_CATALOG.find((m) => m.model === finalModel) ?? primaryCatalog;

  const finalQuality = shouldEscalate
    ? Number(Math.min(0.96, Math.max(qualityFloor + 0.04, finalCatalog.avgQuality + 0.03)).toFixed(2))
    : initialQuality;

  const primaryCost = computePromptCost(primaryModel, tokensIn, tokensOut);
  const escalationCost = shouldEscalate ? computePromptCost(finalModel, tokensIn, tokensOut) : 0;
  const totalCost = Number((primaryCost + escalationCost).toFixed(5));

  const baselineCost = includeBaseline
    ? computePromptCost('claude-sonnet', tokensIn, tokensOut)
    : null;
  const savedPercent =
    baselineCost !== null && baselineCost > 0
      ? Math.max(0, Math.round(((baselineCost - totalCost) / baselineCost) * 100))
      : null;

  const primaryLatencySec = Number((primaryCatalog.baseLatencyMs / 1000).toFixed(1));
  const totalLatencySec = shouldEscalate
    ? Number(((primaryCatalog.baseLatencyMs + finalCatalog.baseLatencyMs) / 1000).toFixed(1))
    : primaryLatencySec;

  const now = new Date();
  const timeStr = `${now.getHours().toString().padStart(2, '0')}:${now
    .getMinutes()
    .toString()
    .padStart(2, '0')}`;

  const steps: PlaygroundTraceStep[] = [
    {
      step: 1,
      title: 'Classify complexity',
      detail: routingConfig.classifier.mode,
      rightText: `${tier}, ${complexityScore.toFixed(2)}`,
    },
    {
      step: 2,
      title: 'Pick model',
      detail:
        routingMode === 'Cost-first (prefer local/cheapest)'
          ? `Cost-first routes to ${primaryModel}`
          : `${tier} tier routes to ${primaryModel} first`,
      rightText: '14 ms',
    },
    {
      step: 3,
      title: shouldEscalate ? 'Generate (primary)' : 'Generate',
      detail: `${tokensIn} tokens in, ${tokensOut} tokens out`,
      rightText: `${primaryLatencySec.toFixed(1)} s`,
    },
    shouldEscalate
      ? {
          step: 4,
          title: `Escalate to ${finalModel}`,
          detail: `${initialQuality.toFixed(2)} fell below ${qualityFloor.toFixed(2)} floor; re-ran and improved to ${finalQuality.toFixed(2)}`,
          rightText: finalQuality.toFixed(2),
        }
      : {
          step: 4,
          title: 'Score quality',
          detail:
            finalQuality >= qualityFloor
              ? `${finalQuality.toFixed(2)} is above the ${qualityFloor.toFixed(2)} floor, so no escalation`
              : `${finalQuality.toFixed(2)} is below the ${qualityFloor.toFixed(2)} floor (no escalation target)`,
          rightText: finalQuality.toFixed(2),
        },
  ];

  return {
    id: `pg-${Date.now()}`,
    time: timeStr,
    prompt: trimmed,
    tier,
    complexityScore,
    modelDisplay: shouldEscalate ? `${primaryModel}, then ${finalModel}` : finalModel,
    finalModel,
    escalated: shouldEscalate,
    cost: totalCost,
    baselineCost,
    savedPercent,
    quality: finalQuality,
    latencySeconds: totalLatencySec,
    tokensIn,
    tokensOut,
    steps,
    responseParagraphs: buildTailoredResponse(trimmed, tier),
  };
}
