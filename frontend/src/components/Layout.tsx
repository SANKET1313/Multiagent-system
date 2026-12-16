import { Outlet } from 'react-router-dom';
import { Sidebar } from './Sidebar';

export function Layout() {
  return (
    <div className="min-h-screen w-full bg-[#1a1a1a] p-6 flex items-stretch justify-center box-border">
      <div className="w-full max-w-[1440px] min-h-[calc(100vh-48px)] bg-[#1f1f1f] border border-[#363636] rounded-[18px] overflow-hidden flex">
        <Sidebar />
        <main className="flex-1 min-w-0 bg-[#1f1f1f] px-11 py-9 overflow-y-auto">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
