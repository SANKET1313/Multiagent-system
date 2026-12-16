import { Tier } from '../data/mock';

const TIER_BADGE_STYLES: Record<Tier, string> = {
  Simple: 'bg-[#1d344e] text-[#4da1ff]',
  Moderate: 'bg-[#45281a] text-[#f37330]',
  Complex: 'bg-[#153932] text-[#00b894]',
};

interface TierBadgeProps {
  tier: Tier;
  className?: string;
}

export function TierBadge({ tier, className = '' }: TierBadgeProps) {
  return (
    <span
      className={`inline-block px-2.5 py-0.5 rounded-[6px] text-[13px] font-medium leading-snug ${TIER_BADGE_STYLES[tier]} ${className}`}
    >
      {tier}
    </span>
  );
}
