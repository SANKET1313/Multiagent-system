interface PlaceholderPageProps {
  title: string;
}

export function PlaceholderPage({ title }: PlaceholderPageProps) {
  return (
    <div className="flex flex-col">
      <h1 className="text-[28px] leading-tight font-semibold tracking-[-0.015em] text-[#f2f2f2] mb-2">
        {title}
      </h1>
      <p className="text-[15px] text-[#999999]">
        This section is a placeholder in this frontend preview.
      </p>
    </div>
  );
}
