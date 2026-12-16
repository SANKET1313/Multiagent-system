import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { Layout } from './components/Layout';
import { AppStateProvider } from './context/AppStateContext';
import { DemoMode } from './pages/DemoMode';
import { Escalations } from './pages/Escalations';
import { Overview } from './pages/Overview';
import { Playground } from './pages/Playground';
import { RequestLog } from './pages/RequestLog';
import { RoutingConfig } from './pages/RoutingConfig';

export function App() {
  return (
    <AppStateProvider>
      <BrowserRouter>
        <Routes>
          <Route element={<Layout />}>
            <Route path="/" element={<Overview />} />
            <Route path="/playground" element={<Playground />} />
            <Route path="/routing-config" element={<RoutingConfig />} />
            <Route path="/escalations" element={<Escalations />} />
            <Route path="/request-log" element={<RequestLog />} />
            <Route path="/demo-mode" element={<DemoMode />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AppStateProvider>
  );
}

export default App;
