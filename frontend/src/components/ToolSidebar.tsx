import React from 'react';
import {
  MousePointer2, Type, Eraser, Sparkles,
  QrCode, UserPlus, ScanLine, Layers, Plus
} from 'lucide-react';

export type ActiveTool = 'select' | 'ocr' | 'inpaint' | 'sam' | 'rembg' | 'barcode' | 'scan';
export type LassoMode = 'smart' | 'ai' | 'exact';

interface Props {
  activeTool: ActiveTool;
  onSelectTool: (tool: ActiveTool) => void;
  hasImage: boolean;
  onOpenBarcodeModal: () => void;
  onUploadReplacementPhoto: (file: File) => void;
  onAddNewText: () => void;
  samMode: LassoMode;
  onChangeSamMode: (mode: LassoMode) => void;
}

export const ToolSidebar: React.FC<Props> = ({
  activeTool,
  onSelectTool,
  hasImage,
  onOpenBarcodeModal,
  onUploadReplacementPhoto,
  onAddNewText,
  samMode,
  onChangeSamMode,
}) => {
  const photoInputRef = React.useRef<HTMLInputElement>(null);

  const tools = [
    {
      id: 'select' as ActiveTool,
      label: 'Select',
      desc: 'Move, resize & rotate objects',
      icon: MousePointer2,
    },
    {
      id: 'ocr' as ActiveTool,
      label: 'Detect Text',
      desc: 'Draw loop around text you want to edit',
      icon: Type,
    },
    {
      id: 'inpaint' as ActiveTool,
      label: 'Erase Text',
      desc: 'Erase text cleanly without losing background',
      icon: Eraser,
    },
    {
      id: 'sam' as ActiveTool,
      label: 'Lasso Object',
      desc: 'Draw loop around photo/logo (or click) to isolate/erase',
      icon: Sparkles,
    },
  ];

  return (
    <aside className="w-16 md:w-56 bg-slate-900 border-r border-slate-800 flex flex-col justify-between p-2 select-none z-10">
      <div className="space-y-1">
        <div className="px-3 py-2 text-[10px] font-bold text-slate-500 uppercase tracking-wider hidden md:block">
          Editing Tools
        </div>

        {tools.map((t) => {
          const Icon = t.icon;
          const isActive = activeTool === t.id;
          return (
            <div key={t.id}>
              <button
                disabled={!hasImage}
                onClick={() => onSelectTool(t.id)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left transition-all ${
                  isActive
                    ? 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30 shadow-sm'
                    : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
                } disabled:opacity-30 disabled:cursor-not-allowed`}
                title={t.desc}
              >
                <Icon className="w-5 h-5 flex-shrink-0" />
                <div className="hidden md:block overflow-hidden">
                  <div className="text-xs font-semibold leading-tight">{t.label}</div>
                  <div className="text-[10px] text-slate-500 truncate">{t.desc}</div>
                </div>
              </button>

              {t.id === 'sam' && isActive && (
                <div className="hidden md:grid grid-cols-3 gap-1 mt-1 px-1.5 py-1 bg-slate-950/70 rounded-lg border border-slate-800">
                  <button
                    type="button"
                    onClick={() => onChangeSamMode('smart')}
                    title="Snaps loop to object edges (<150ms)"
                    className={`py-1 rounded text-[10px] font-semibold transition-colors ${
                      samMode === 'smart' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Smart
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeSamMode('ai')}
                    title="AI portrait & subject cutout (~400ms)"
                    className={`py-1 rounded text-[10px] font-semibold transition-colors ${
                      samMode === 'ai' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    AI Cut
                  </button>
                  <button
                    type="button"
                    onClick={() => onChangeSamMode('exact')}
                    title="Keep exact drawn loop"
                    className={`py-1 rounded text-[10px] font-semibold transition-colors ${
                      samMode === 'exact' ? 'bg-emerald-600 text-white' : 'text-slate-400 hover:text-slate-200'
                    }`}
                  >
                    Exact
                  </button>
                </div>
              )}
            </div>
          );
        })}

        <div className="pt-3 border-t border-slate-800/80 my-2">
          <div className="px-3 py-1.5 text-[10px] font-bold text-slate-500 uppercase tracking-wider hidden md:block">
            Asset Injection
          </div>

          <button
            disabled={!hasImage}
            onClick={onAddNewText}
            className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition-all border border-transparent disabled:opacity-30 disabled:cursor-not-allowed"
            title="Insert a new editable text box anywhere on canvas"
          >
            <Plus className="w-5 h-5 flex-shrink-0 text-cyan-400" />
            <div className="hidden md:block">
              <div className="text-xs font-semibold leading-tight">Add Text Box</div>
              <div className="text-[10px] text-slate-500">Custom typography</div>
            </div>
          </button>

          {/* New Photo with Auto rembg */}
          <input
            type="file"
            ref={photoInputRef}
            onChange={(e) => {
              if (e.target.files && e.target.files[0]) {
                onUploadReplacementPhoto(e.target.files[0]);
              }
            }}
            accept="image/*"
            className="hidden"
          />
          <button
            disabled={!hasImage}
            onClick={() => photoInputRef.current?.click()}
            className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition-all border border-transparent disabled:opacity-30 disabled:cursor-not-allowed"
            title="Upload photo / avatar / logo with automatic background stripper"
          >
            <UserPlus className="w-5 h-5 flex-shrink-0 text-emerald-400" />
            <div className="hidden md:block">
              <div className="text-xs font-semibold leading-tight">Swap Photo</div>
              <div className="text-[10px] text-slate-500">Auto rembg cutout</div>
            </div>
          </button>

          {/* Barcode & QR Generator */}
          <button
            disabled={!hasImage}
            onClick={onOpenBarcodeModal}
            className="w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 transition-all border border-transparent disabled:opacity-30 disabled:cursor-not-allowed"
            title="Generate scannable 1D Barcode (Code 128) or 2D QR Code"
          >
            <QrCode className="w-5 h-5 flex-shrink-0 text-amber-400" />
            <div className="hidden md:block">
              <div className="text-xs font-semibold leading-tight">Add Barcode / QR</div>
              <div className="text-[10px] text-slate-500">Scannable card data</div>
            </div>
          </button>

          {/* Scan Existing Barcode */}
          <button
            disabled={!hasImage}
            onClick={() => onSelectTool('scan')}
            className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-xl text-left transition-all ${
              activeTool === 'scan'
                ? 'bg-cyan-500/15 text-cyan-400 border border-cyan-500/30'
                : 'text-slate-400 hover:text-slate-200 hover:bg-slate-800/60 border border-transparent'
            } disabled:opacity-30 disabled:cursor-not-allowed`}
            title="Scan & inspect barcode currently on uploaded card"
          >
            <ScanLine className="w-5 h-5 flex-shrink-0 text-violet-400" />
            <div className="hidden md:block">
              <div className="text-xs font-semibold leading-tight">Read Barcode</div>
              <div className="text-[10px] text-slate-500">Inspect card payload</div>
            </div>
          </button>
        </div>
      </div>

      <div className="hidden md:block px-3 py-2 bg-slate-950/40 rounded-xl border border-slate-800/50">
        <div className="flex items-center gap-2 text-[11px] text-slate-400 font-medium mb-1">
          <Layers className="w-3.5 h-3.5 text-cyan-400" />
          <span>Quick Tip</span>
        </div>
        <p className="text-[10px] text-slate-500 leading-normal">
          Pick <strong className="text-slate-400">Detect Text</strong> and draw a loop around the exact text you want to edit or erase.
        </p>
      </div>
    </aside>
  );
};
