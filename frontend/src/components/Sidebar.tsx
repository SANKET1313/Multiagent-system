import { NavLink } from 'react-router-dom';
import { BarChart2, Play, Settings, Bell, FileText } from 'lucide-react';
import { useAppState } from '../context/AppStateContext';

const NAV_ITEMS = [
  { to: '/', label: 'Overview', icon: BarChart2, end: true },
  { to: '/playground', label: 'Playground', icon: Play, end: false },
  { to: '/routing-config', label: 'Routing config', icon: Settings, end: false },
  { to: '/escalations', label: 'Escalations', icon: Bell, end: false },
  { to: '/request-log', label: 'Request log', icon: FileText, end: false },
];

export function Sidebar() {
  const { demoEnabled, currentData } = useAppState();

  return (
    <aside className="w-[300px] shrink-0 bg-[#2a2a2a] border-r border-[#363636] flex flex-col px-7 pt-9 pb-8 select-none">
      <h1 className="text-[22px] leading-tight font-semibold tracking-[-0.01em] text-[#f2f2f2] mb-8 px-1">
        LLM Cost Autopilot
      </h1>

      <nav className="flex flex-col gap-1.5" aria-label="Main navigation">
        {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
          <NavLink
            key={to}
            to={to}
            end={end}
            className={({ isActive }) =>
              [
                'flex items-center gap-3.5 px-4 py-3 rounded-[12px] text-[15px] transition-colors',
                isActive
                  ? 'bg-[#4a4a4a] text-[#f2f2f2] font-medium'
                  : 'text-[#999999] hover:text-[#f2f2f2] hover:bg-[#343434]',
              ].join(' ')
            }
          >
            <Icon className="w-[18px] h-[18px] shrink-0 stroke-[1.8]" />
            <span>{label}</span>
          </NavLink>
        ))}
      </nav>

      <div className="mt-7 flex flex-col gap-3.5">
        <div className="px-2 text-[15px] text-[#999999]">
          Window: {currentData.windowDays} days
        </div>

        <NavLink
          to="/demo-mode"
          className={({ isActive }) => {
            if (isActive) {
              return 'px-4 py-3 rounded-[12px] text-[15px] font-medium bg-[#1e4068] border border-[#2a7de1] text-[#f2f2f2] transition-colors';
            }
            if (demoEnabled) {
              return 'px-4 py-3 rounded-[12px] text-[15px] font-medium bg-[#1a2531] border border-transparent text-[#3888e8] hover:bg-[#1f2e3f] transition-colors';
            }
            return 'px-4 py-3 rounded-[12px] text-[15px] font-medium bg-[#232323] border border-[#363636] text-[#999999] hover:text-[#f2f2f2] transition-colors';
          }}
        >
          Demo mode
        </NavLink>
      </div>
    </aside>
  );
}
