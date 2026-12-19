import type { WorkspaceTab } from '../pipeline/types';

interface HeaderProps {
  activeTab: WorkspaceTab;
  onSelectTab: (tab: WorkspaceTab) => void;
  onExportCsv: () => void;
  onExportJson?: () => void;
  canExport: boolean;
  isUpdating?: boolean;
}

const NAV_ITEMS: Array<{ id: WorkspaceTab; label: string }> = [
  { id: 'ibw', label: 'IBW Studio' },
  { id: 'explorer', label: 'Explorer' },
  { id: 'registration', label: 'Registration' },
  { id: 'spectroscopy', label: 'Spectroscopy' },
  { id: 'physics', label: 'LDOS & Taxonomy' },
  { id: 'log_transfer', label: 'Log & Transfer' },
];

export function Header({
  activeTab,
  onSelectTab,
  onExportCsv,
  onExportJson,
  canExport,
  isUpdating = false,
}: HeaderProps) {
  return (
    <header className="sticky top-0 z-30 bg-[#FAF9F6] border-b border-[#E5E5E5]">
      <div className="max-w-[1360px] mx-auto px-5 sm:px-8 h-14 flex items-center justify-between gap-4 sm:gap-8">
        {/* Editorial serif masthead wordmark */}
        <a
          href="#ibw"
          onClick={(e) => {
            e.preventDefault();
            onSelectTab('ibw');
          }}
          className="font-serif text-lg sm:text-[19px] font-semibold tracking-[-0.01em] text-[#1A1A1A] whitespace-nowrap shrink-0"
        >
          MoS₂ <span className="italic font-normal text-[#525252]">cAFM Lab</span>
        </a>

        {/* Desktop navigation */}
        <nav
          aria-label="Primary workbench views"
          className="hidden md:flex items-center gap-6 lg:gap-7 text-[13px]"
        >
          {NAV_ITEMS.map((item) => {
            const isActive = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectTab(item.id)}
                aria-current={isActive ? 'page' : undefined}
                className={`relative h-14 inline-flex items-center transition-colors whitespace-nowrap shrink-0 ${
                  isActive
                    ? 'text-[#1E3A5F] font-medium'
                    : 'text-[#525252] hover:text-[#1A1A1A]'
                }`}
              >
                {item.label}
                {isActive && (
                  <span
                    aria-hidden="true"
                    className="absolute inset-x-0 bottom-0 h-[1.5px] bg-[#1E3A5F]"
                  />
                )}
              </button>
            );
          })}
        </nav>

        {/* Primary export actions */}
        <div className="flex items-center gap-2 shrink-0">
          {isUpdating && (
            <span
              className="text-[11px] font-mono text-[#1E3A5F] mr-1 whitespace-nowrap"
              aria-live="polite"
            >
              Updating…
            </span>
          )}
          {onExportJson && (
            <button
              type="button"
              onClick={onExportJson}
              disabled={!canExport}
              className="px-3 py-1.5 text-[12px] font-medium text-[#525252] border border-[#C9C6BE] hover:text-[#1A1A1A] hover:border-[#1A1A1A] disabled:opacity-35 transition-colors whitespace-nowrap shrink-0"
            >
              Export JSON
            </button>
          )}
          <button
            type="button"
            onClick={onExportCsv}
            disabled={!canExport}
            className="px-3.5 py-1.5 text-[12px] font-medium text-[#1A1A1A] border border-[#1A1A1A] hover:bg-[#1E3A5F] hover:text-white hover:border-[#1E3A5F] disabled:opacity-35 transition-colors whitespace-nowrap shrink-0"
          >
            Export CSV
          </button>
        </div>
      </div>

      {/* Compact mobile navigation row */}
      <nav
        aria-label="Mobile workbench views"
        className="md:hidden border-t border-[#E5E5E5] px-4 overflow-x-auto flex items-center gap-5"
      >
        {NAV_ITEMS.map((item) => {
          const isActive = activeTab === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              aria-current={isActive ? 'page' : undefined}
              className={`py-2.5 text-xs whitespace-nowrap shrink-0 border-b-[1.5px] transition-colors ${
                isActive
                  ? 'border-[#1E3A5F] text-[#1E3A5F] font-medium'
                  : 'border-transparent text-[#525252]'
              }`}
            >
              {item.label}
            </button>
          );
        })}
      </nav>
    </header>
  );
}
