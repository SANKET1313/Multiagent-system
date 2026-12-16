import React, { createContext, useContext, useMemo, useState } from 'react';
import {
  SCENARIOS,
  ScenarioData,
  ScenarioId,
  runScenarioSimulation,
} from '../data/mock';
import {
  DEFAULT_ROUTING_CONFIG,
  INITIAL_PLAYGROUND_RUNS,
  PlaygroundRunResult,
  RoutingConfigState,
} from '../data/autopilotData';

interface AppStateContextValue {
  demoEnabled: boolean;
  activeScenarioId: ScenarioId;
  currentData: ScenarioData;
  simulationCount: number;
  routingConfig: RoutingConfigState;
  playgroundRuns: PlaygroundRunResult[];
  setDemoEnabled: (enabled: boolean) => void;
  selectScenario: (id: ScenarioId) => void;
  runSimulation: () => void;
  resetData: () => void;
  exitDemoMode: () => void;
  saveRoutingConfig: (config: RoutingConfigState) => void;
  addPlaygroundRun: (run: PlaygroundRunResult) => void;
}

const AppStateContext = createContext<AppStateContextValue | null>(null);

export function AppStateProvider({ children }: { children: React.ReactNode }) {
  const [demoEnabled, setDemoEnabled] = useState<boolean>(true);
  const [activeScenarioId, setActiveScenarioId] = useState<ScenarioId>('balanced');
  const [simulationCounts, setSimulationCounts] = useState<Record<ScenarioId, number>>({
    balanced: 0,
    'support-bot': 0,
    'code-assistant': 0,
  });
  const [simulatedScenarios, setSimulatedScenarios] = useState<Record<ScenarioId, ScenarioData>>({
    balanced: SCENARIOS.balanced,
    'support-bot': SCENARIOS['support-bot'],
    'code-assistant': SCENARIOS['code-assistant'],
  });
  const [routingConfig, setRoutingConfig] = useState<RoutingConfigState>(
    DEFAULT_ROUTING_CONFIG
  );
  const [playgroundRuns, setPlaygroundRuns] = useState<PlaygroundRunResult[]>(
    INITIAL_PLAYGROUND_RUNS
  );

  const selectScenario = (id: ScenarioId) => {
    setActiveScenarioId(id);
  };

  const runSimulation = () => {
    const nextCount = simulationCounts[activeScenarioId] + 1;
    setSimulationCounts((prev) => ({
      ...prev,
      [activeScenarioId]: nextCount,
    }));
    setSimulatedScenarios((prev) => ({
      ...prev,
      [activeScenarioId]: runScenarioSimulation(prev[activeScenarioId], nextCount),
    }));
  };

  const resetData = () => {
    setSimulationCounts((prev) => ({
      ...prev,
      [activeScenarioId]: 0,
    }));
    setSimulatedScenarios((prev) => ({
      ...prev,
      [activeScenarioId]: SCENARIOS[activeScenarioId],
    }));
  };

  const exitDemoMode = () => {
    setDemoEnabled(false);
  };

  const saveRoutingConfig = (config: RoutingConfigState) => {
    setRoutingConfig(config);
  };

  const addPlaygroundRun = (run: PlaygroundRunResult) => {
    setPlaygroundRuns((prev) => [run, ...prev]);
  };

  const currentData = useMemo(
    () => simulatedScenarios[activeScenarioId],
    [simulatedScenarios, activeScenarioId]
  );

  const value: AppStateContextValue = {
    demoEnabled,
    activeScenarioId,
    currentData,
    simulationCount: simulationCounts[activeScenarioId],
    routingConfig,
    playgroundRuns,
    setDemoEnabled,
    selectScenario,
    runSimulation,
    resetData,
    exitDemoMode,
    saveRoutingConfig,
    addPlaygroundRun,
  };

  return (
    <AppStateContext.Provider value={value}>{children}</AppStateContext.Provider>
  );
}

export function useAppState() {
  const ctx = useContext(AppStateContext);
  if (!ctx) {
    throw new Error('useAppState must be used within AppStateProvider');
  }
  return ctx;
}
