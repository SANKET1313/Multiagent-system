import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { DailyCostPoint } from '../data/mock';

interface CostChartProps {
  data: DailyCostPoint[];
}

export function CostChart({ data }: CostChartProps) {
  const maxBaseline = Math.max(...data.map((d) => d.baseline), 1.8);
  const useDefaultTicks = maxBaseline <= 1.85;
  const defaultTicks = [0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8];

  return (
    <div className="flex flex-col">
      <h2 className="text-[18px] font-semibold text-[#f2f2f2] leading-snug mb-2.5">
        Daily cost: Autopilot vs baseline
      </h2>

      <div className="flex items-center gap-6 mb-4 text-[15px] text-[#999999]">
        <div className="flex items-center gap-2">
          <span className="inline-block w-3.5 h-3.5 rounded-[4px] bg-[#2a7de1]" />
          <span>Autopilot</span>
        </div>
        <div className="flex items-center gap-2">
          <span className="inline-block w-3.5 h-[3px] rounded-full bg-[#7a7a7a]" />
          <span>Baseline (dashed)</span>
        </div>
      </div>

      <div className="w-full h-[435px]">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart
            data={data}
            margin={{ top: 8, right: 12, left: -4, bottom: 4 }}
          >
            <CartesianGrid
              vertical={false}
              stroke="#2d2d2d"
              strokeWidth={1}
            />
            <XAxis
              dataKey="day"
              axisLine={{ stroke: '#333333' }}
              tickLine={false}
              tick={{ fill: '#888888', fontSize: 13 }}
              dy={8}
              interval={0}
            />
            <YAxis
              axisLine={false}
              tickLine={false}
              domain={useDefaultTicks ? [0, 1.8] : [0, Math.ceil(maxBaseline * 10) / 10]}
              ticks={useDefaultTicks ? defaultTicks : undefined}
              tick={{ fill: '#888888', fontSize: 13 }}
              tickFormatter={(value: number) => `$${value.toFixed(1)}`}
              width={46}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: '#2a2a2a',
                border: '1px solid #363636',
                borderRadius: '10px',
                color: '#f2f2f2',
                fontSize: '13px',
              }}
              labelFormatter={(day) => `Day ${day}`}
              formatter={(value: number, name: string) => [
                `$${value.toFixed(2)}`,
                name === 'autopilot' ? 'Autopilot' : 'Baseline',
              ]}
            />
            <Line
              type="monotone"
              dataKey="baseline"
              stroke="#858585"
              strokeWidth={2.5}
              strokeDasharray="1 7"
              strokeLinecap="round"
              dot={false}
              activeDot={{ r: 4, fill: '#858585', strokeWidth: 0 }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="autopilot"
              stroke="#2a7de1"
              strokeWidth={3.5}
              dot={false}
              activeDot={{ r: 4, fill: '#2a7de1', strokeWidth: 0 }}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
