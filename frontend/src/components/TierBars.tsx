import { Tier, TierDistribution } from '../data/mock';

interface TierBarsProps {
  items: TierDistribution[];
  colored?: boolean;
  trackClassName?: string;
  barHeightClassName?: string;
  gapClassName?: string;
}

const TIER_COLORS: Record<Tier, string> = {
  Simple: '#2a7de1',
  Moderate: '#f37330',
  Complex: '#00b894',
};

export function TierBars({
  items,
  colored = true,
  trackClassName = 'bg-[#2a2a2a]',
  barHeightClassName = 'h-3.5',
  gapClassName = 'gap-4',
}: TierBarsProps) {
  return (
    <div className={`flex flex-col ${gapClassName}`}>
      {items.map((item) => {
        const fill = colored ? TIER_COLORS[item.tier] : '#2a7de1';
        return (
          <div key={item.tier} className="flex flex-col gap-2">
            <div className="flex items-center justify-between text-[15px] leading-snug">
              <span className="text-[#f2f2f2] font-normal">{item.tier}</span>
              <span className="text-[#999999] font-normal tabular-nums">
                {item.percentage}%
              </span>
            </div>
            <div
              className={`w-full ${barHeightClassName} ${trackClassName} rounded-[5px] overflow-hidden`}
            >
              <div
                className="h-full rounded-[5px] transition-all duration-300"
                style={{
                  width: `${item.percentage}%`,
                  backgroundColor: fill,
                }}
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
