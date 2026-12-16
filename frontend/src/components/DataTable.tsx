import React from 'react';

export interface DataTableColumn<T> {
  key: string;
  header: string;
  align?: 'left' | 'right';
  headerClassName?: string;
  cellClassName?: string;
  render: (row: T) => React.ReactNode;
}

interface DataTableProps<T> {
  columns: DataTableColumn<T>[];
  data: T[];
  keyExtractor: (row: T) => string;
  emptyMessage?: string;
  rowPaddingClassName?: string;
  borderColorClassName?: string;
  onRowClick?: (row: T) => void;
}

export function DataTable<T>({
  columns,
  data,
  keyExtractor,
  emptyMessage = 'No matching records.',
  rowPaddingClassName = 'py-3',
  borderColorClassName = 'border-[#2d2d2d]',
  onRowClick,
}: DataTableProps<T>) {
  return (
    <div className="w-full overflow-x-auto">
      <table className="w-full border-collapse text-left">
        <thead>
          <tr className={`border-b ${borderColorClassName}`}>
            {columns.map((col) => (
              <th
                key={col.key}
                className={[
                  'pb-2.5 text-[14px] font-normal text-[#999999] whitespace-nowrap',
                  col.align === 'right' ? 'text-right' : 'text-left',
                  col.headerClassName ?? '',
                ].join(' ')}
              >
                {col.header}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {data.length === 0 ? (
            <tr>
              <td
                colSpan={columns.length}
                className="py-10 text-center text-[15px] text-[#999999]"
              >
                {emptyMessage}
              </td>
            </tr>
          ) : (
            data.map((row) => (
              <tr
                key={keyExtractor(row)}
                onClick={onRowClick ? () => onRowClick(row) : undefined}
                className={[
                  `border-b ${borderColorClassName} last:border-b-0`,
                  onRowClick ? 'hover:bg-[#333333]/60 cursor-pointer transition-colors' : '',
                ].join(' ')}
              >
                {columns.map((col) => (
                  <td
                    key={col.key}
                    className={[
                      rowPaddingClassName,
                      'text-[15px] text-[#f2f2f2] whitespace-nowrap',
                      col.align === 'right' ? 'text-right' : 'text-left',
                      col.cellClassName ?? '',
                    ].join(' ')}
                  >
                    {col.render(row)}
                  </td>
                ))}
              </tr>
            ))
          )}
        </tbody>
      </table>
    </div>
  );
}
