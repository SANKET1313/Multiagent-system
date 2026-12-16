import React from 'react';

interface KpiCardProps {
  label: string;
  value: React.ReactNode;
  subtext?: string;
  subtextColor?: string;
  minHeightClassName?: string;
}

export function KpiCard({
  label,
  value,
  subtext,
  subtextColor = 'text-[#4fc95a]',
  minHeightClassName = 'min-h-[176px]',
}: KpiCardProps) {
  return (
    <div className={`bg-[#2a2a2a] rounded-[16px] px-6 py-6 flex flex-col justify-start ${minHeightClassName}`}>
      <span className="text-[16px] text-[#999999] font-normal leading-snug mb-3">
        {label}
      </span>
      <div className="text-[36px] leading-[1.15] font-semibold tracking-[-0.02em] text-[#f2f2f2]">
        {value}
      </div>
      {subtext ? (
        <div className={`text-[15px] leading-[1.35] mt-2.5 font-normal ${subtextColor}`}>
          {subtext}
        </div>
      ) : null}
    </div>
  );
}
