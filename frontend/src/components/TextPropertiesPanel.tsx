import React from 'react';
import {
  Bold, Italic, Underline, AlignLeft, AlignCenter,
  AlignRight, ArrowUp, ArrowDown, Trash2, Type, Eye, Lock, Unlock,
  AlignHorizontalJustifyCenter, AlignVerticalJustifyCenter
} from 'lucide-react';
import type { FontCandidate } from '../services/api';

interface TextVariationMeta {
  aiPick: { fontFamily: string; fontWeight: string; fontStyle: 'normal' | 'italic' };
  fontCandidates: FontCandidate[];
  colorCandidates: string[];
  originalPatchDataUrl: string | null;
}

interface Props {
  activeText: {
    text: string;
    fontFamily: string;
    fontSize: number;
    fill: string;
    fontWeight: string;
    fontStyle: string;
    underline: boolean;
    textAlign: string;
    charSpacing: number;
    strokeWidth: number;
    opacity: number;
  } | null;
  textMeta?: TextVariationMeta | null;
  lockOriginalBounds?: boolean;
  isPeekingOriginal?: boolean;
  onToggleLockBounds?: () => void;
  onPeekOriginalChange?: (peeking: boolean) => void;
  onSelectFontCandidate?: (cand: FontCandidate) => void;
  onPreviewFontCandidate?: (cand: FontCandidate) => void;
  onRevertFontPreview?: () => void;
  onChangeTextProp: (prop: string, value: any) => void;
  onOpenColorPanel: () => void;
  onBringForward: () => void;
  onSendBackward: () => void;
  onDeleteSelected: () => void;
  onCenterHorizontal: () => void;
  onCenterVertical: () => void;
}

const FONTS = [
  'Inter',
  'Montserrat',
  'Jost',
  'DM Sans',
  'Plus Jakarta Sans',
  'Work Sans',
  'Barlow',
  'Barlow Condensed',
  'Roboto',
  'Open Sans',
  'Lato',
  'Poppins',
  'Nunito Sans',
  'Source Sans 3',
  'Raleway',
  'Oswald',
  'Bebas Neue',
  'Playfair Display',
  'Merriweather',
  'EB Garamond',
  'Libre Baskerville',
  'Lora',
  'Cinzel',
  'Roboto Slab',
  'Arvo',
  'JetBrains Mono',
  'IBM Plex Mono',
  'Dancing Script',
  'Arial',
  'Helvetica',
  'Segoe UI',
  'Calibri',
  'Verdana',
  'Tahoma',
  'Georgia',
  'Times New Roman',
  'Courier New',
  'Impact',
];

const PRESET_COLORS = [
  '#000000', '#ffffff', '#1e293b', '#64748b',
  '#dc2626', '#ea580c', '#f59e0b', '#10b981',
  '#06b6d4', '#3b82f6', '#6366f1', '#8b5cf6'
];

export const TextPropertiesPanel: React.FC<Props> = ({
  activeText,
  textMeta,
  lockOriginalBounds = true,
  isPeekingOriginal = false,
  onToggleLockBounds,
  onPeekOriginalChange,
  onSelectFontCandidate,
  onPreviewFontCandidate,
  onRevertFontPreview,
  onChangeTextProp,
  onOpenColorPanel,
  onBringForward,
  onSendBackward,
  onDeleteSelected,
  onCenterHorizontal,
  onCenterVertical,
}) => {
  if (!activeText) return null;

  const numericWeight = parseInt(String(activeText.fontWeight), 10);
  const isBold = activeText.fontWeight === 'bold' || (!isNaN(numericWeight) && numericWeight >= 600);
  const isItalic = activeText.fontStyle === 'italic';
  const availableFonts = FONTS.some(
    (f) => f.toLowerCase() === activeText.fontFamily.toLowerCase()
  )
    ? FONTS
    : [activeText.fontFamily, ...FONTS];
  const samplePreviewWord = activeText.text.trim().split(/\s+/)[0] || 'Sample';

  return (
    <aside className="w-64 bg-slate-900 border-l border-slate-800 p-4 select-none overflow-y-auto z-10 flex flex-col justify-between">
      <div className="space-y-4">
        <div className="flex items-center justify-between pb-2 border-b border-slate-800">
          <div className="flex items-center gap-1.5 text-xs font-bold text-white uppercase tracking-wider">
            <Type className="w-3.5 h-3.5 text-cyan-400" />
            <span>Text Typography</span>
          </div>
          <button
            onClick={onDeleteSelected}
            title="Delete this layer"
            className="p-1 text-slate-400 hover:text-red-400 hover:bg-slate-800 rounded transition-colors"
          >
            <Trash2 className="w-4 h-4" />
          </button>
        </div>

        {/* Hold to Peek Original Pre-Edit Pixel Snapshot */}
        {textMeta?.originalPatchDataUrl && onPeekOriginalChange && (
          <button
            type="button"
            onMouseDown={() => onPeekOriginalChange(true)}
            onMouseUp={() => onPeekOriginalChange(false)}
            onMouseLeave={() => onPeekOriginalChange(false)}
            onTouchStart={() => onPeekOriginalChange(true)}
            onTouchEnd={() => onPeekOriginalChange(false)}
            className={`w-full py-2 px-2.5 rounded-lg border text-xs font-semibold flex items-center justify-center gap-1.5 transition-all ${
              isPeekingOriginal
                ? 'bg-cyan-500 text-white border-cyan-400 shadow-lg shadow-cyan-500/25'
                : 'bg-slate-800/90 hover:bg-slate-800 text-cyan-300 border-cyan-500/35'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>{isPeekingOriginal ? 'Showing Original...' : 'Hold to Peek Original'}</span>
          </button>
        )}

        {/* Matched Font Variations (Hover = Live Preview, Click = Auto-Fit & Apply) */}
        {textMeta && textMeta.fontCandidates.length > 0 && (
          <div className="space-y-1.5">
            <div className="flex items-center justify-between">
              <label className="text-[11px] font-semibold text-slate-300">
                Matched Fonts ({textMeta.fontCandidates.length})
              </label>
              {onToggleLockBounds && (
                <button
                  type="button"
                  onClick={onToggleLockBounds}
                  title="Auto-fit candidate fonts to exact original width & height"
                  className={`flex items-center gap-1 px-1.5 py-0.5 rounded text-[10px] font-medium border transition-colors ${
                    lockOriginalBounds
                      ? 'bg-cyan-500/15 border-cyan-500/40 text-cyan-300'
                      : 'bg-slate-800 border-slate-700 text-slate-400'
                  }`}
                >
                  {lockOriginalBounds ? <Lock className="w-2.5 h-2.5" /> : <Unlock className="w-2.5 h-2.5" />}
                  <span>Lock Box</span>
                </button>
              )}
            </div>

            <div
              className="space-y-1 max-h-48 overflow-y-auto pr-0.5"
              onMouseLeave={() => onRevertFontPreview?.()}
            >
              {textMeta.fontCandidates.map((cand, idx) => {
                const isSelected =
                  activeText.fontFamily.toLowerCase() === cand.fontFamily.toLowerCase() &&
                  String(activeText.fontWeight) === String(cand.fontWeight) &&
                  String(activeText.fontStyle) === String(cand.fontStyle);
                const isAiPick =
                  textMeta.aiPick.fontFamily.toLowerCase() === cand.fontFamily.toLowerCase() &&
                  String(textMeta.aiPick.fontWeight) === String(cand.fontWeight) &&
                  textMeta.aiPick.fontStyle === cand.fontStyle;
                const pct = Math.max(1, Math.min(99, Math.round((cand.confidence || 0.5) * 100)));

                return (
                  <button
                    key={`${cand.fontFamily}-${cand.fontWeight}-${cand.fontStyle}-${idx}`}
                    type="button"
                    onMouseEnter={() => onPreviewFontCandidate?.(cand)}
                    onClick={() => onSelectFontCandidate?.(cand)}
                    className={`w-full text-left px-2.5 py-1.5 rounded-lg border transition-all ${
                      isSelected
                        ? 'bg-cyan-500/20 border-cyan-400 text-white'
                        : 'bg-slate-950/60 hover:bg-slate-800 border-slate-800 hover:border-slate-600 text-slate-200'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span
                        className="text-xs truncate"
                        style={{
                          fontFamily: `"${cand.fontFamily}", sans-serif`,
                          fontWeight: cand.fontWeight,
                          fontStyle: cand.fontStyle,
                        }}
                      >
                        {samplePreviewWord}
                      </span>
                      <div className="flex items-center gap-1 shrink-0">
                        {isAiPick && (
                          <span className="px-1 py-0.2 rounded bg-cyan-500/25 text-cyan-300 text-[9px] font-bold">
                            AI
                          </span>
                        )}
                        <span className="text-[10px] font-mono text-slate-400">{pct}%</span>
                      </div>
                    </div>
                    <div className="text-[10px] text-slate-400 truncate mt-0.5">
                      {cand.fontFamily} · {cand.fontWeight}
                      {cand.fontStyle === 'italic' ? ' Italic' : ''}
                    </div>
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Sampled Ink Color Variations (6 real shades from original text) */}
        {textMeta && textMeta.colorCandidates.length > 0 && (
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-[11px] font-semibold text-slate-300">Matched Ink Shades</label>
              <span className="text-[10px] font-mono text-slate-400 uppercase">{activeText.fill}</span>
            </div>
            <div className="grid grid-cols-6 gap-1.5">
              {textMeta.colorCandidates.map((hex, idx) => {
                const isSelected = activeText.fill.toLowerCase() === hex.toLowerCase();
                return (
                  <button
                    key={`${hex}-${idx}`}
                    type="button"
                    title={`${hex.toUpperCase()}${idx === 0 ? ' (Primary Ink)' : ''}`}
                    onClick={() => onChangeTextProp('fill', hex)}
                    style={{ backgroundColor: hex }}
                    className={`w-7 h-7 rounded-full border transition-transform ${
                      isSelected
                        ? 'border-white ring-2 ring-cyan-400 scale-110'
                        : 'border-slate-600 hover:scale-105'
                    }`}
                  />
                );
              })}
            </div>
          </div>
        )}

        {/* Font Family */}
        <div>
          <label className="text-[11px] font-semibold text-slate-400 mb-1 block">Font Family</label>
          <select
            value={activeText.fontFamily}
            onChange={(e) => onChangeTextProp('fontFamily', e.target.value)}
            className="w-full px-2.5 py-1.5 text-xs rounded-lg border border-slate-700 bg-slate-800 text-white focus:outline-none focus:border-cyan-500"
          >
            {availableFonts.map((font) => (
              <option key={font} value={font} style={{ fontFamily: font }}>
                {font}
              </option>
            ))}
          </select>
        </div>

        {/* Font Size & Weight */}
        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="text-[11px] font-semibold text-slate-400 mb-1 block">Size (px)</label>
            <input
              type="number"
              min={6}
              max={200}
              value={Math.round(activeText.fontSize)}
              onChange={(e) => onChangeTextProp('fontSize', parseInt(e.target.value) || 12)}
              className="w-full px-2.5 py-1.5 text-xs rounded-lg border border-slate-700 bg-slate-800 text-white focus:outline-none focus:border-cyan-500"
            />
          </div>

          <div>
            <label className="text-[11px] font-semibold text-slate-400 mb-1 block">Style</label>
            <div className="flex gap-1">
              <button
                type="button"
                onClick={() => onChangeTextProp('fontWeight', isBold ? '400' : '700')}
                className={`flex-1 py-1.5 rounded-lg border flex items-center justify-center transition-colors ${
                  isBold
                    ? 'bg-cyan-500/20 border-cyan-500 text-cyan-400'
                    : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
              >
                <Bold className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => onChangeTextProp('fontStyle', isItalic ? 'normal' : 'italic')}
                className={`flex-1 py-1.5 rounded-lg border flex items-center justify-center transition-colors ${
                  isItalic
                    ? 'bg-cyan-500/20 border-cyan-500 text-cyan-400'
                    : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
              >
                <Italic className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => onChangeTextProp('underline', !activeText.underline)}
                className={`flex-1 py-1.5 rounded-lg border flex items-center justify-center transition-colors ${
                  activeText.underline
                    ? 'bg-cyan-500/20 border-cyan-500 text-cyan-400'
                    : 'border-slate-700 bg-slate-800 text-slate-300 hover:bg-slate-700'
                }`}
              >
                <Underline className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        </div>

        {/* Bold Intensity (Continuous Weight 100..900 + Micro-Stroke Thickness) */}
        <div className="p-2.5 rounded-xl bg-slate-950/60 border border-slate-800/80 space-y-2.5">
          {(() => {
            const curWeight =
              activeText.fontWeight === 'bold'
                ? 700
                : activeText.fontWeight === 'normal'
                ? 400
                : parseInt(String(activeText.fontWeight || '400'), 10) || 400;
            const weightLabel =
              curWeight <= 200
                ? 'Thin'
                : curWeight <= 350
                ? 'Light'
                : curWeight <= 450
                ? 'Regular'
                : curWeight <= 550
                ? 'Medium'
                : curWeight <= 650
                ? 'Semi-Bold'
                : curWeight <= 750
                ? 'Bold'
                : curWeight <= 850
                ? 'Extra-Bold'
                : 'Black';
            const extraStroke = activeText.strokeWidth || 0;

            return (
              <>
                <div>
                  <div className="flex items-center justify-between text-[11px] font-semibold text-slate-300 mb-1">
                    <span>Bold Intensity</span>
                    <span className="font-mono text-cyan-400">
                      {curWeight} · {weightLabel}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      title="Decrease bold weight"
                      onClick={() => onChangeTextProp('fontWeight', String(Math.max(100, curWeight - 50)))}
                      className="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-bold text-slate-200 flex items-center justify-center shrink-0"
                    >
                      −
                    </button>
                    <input
                      type="range"
                      min={100}
                      max={900}
                      step={25}
                      value={Math.max(100, Math.min(900, curWeight))}
                      onChange={(e) => onChangeTextProp('fontWeight', e.target.value)}
                      className="flex-1 accent-cyan-500 h-1.5 bg-slate-800 rounded-lg cursor-pointer"
                    />
                    <button
                      type="button"
                      title="Increase bold weight"
                      onClick={() => onChangeTextProp('fontWeight', String(Math.min(900, curWeight + 50)))}
                      className="w-6 h-6 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-xs font-bold text-slate-200 flex items-center justify-center shrink-0"
                    >
                      +
                    </button>
                  </div>
                </div>

                <div>
                  <div className="flex items-center justify-between text-[10px] font-medium text-slate-400 mb-1">
                    <span>Extra Stroke Thickness</span>
                    <div className="flex items-center gap-1.5">
                      <span className="font-mono text-slate-300">{extraStroke.toFixed(1)} px</span>
                      {extraStroke > 0 && (
                        <button
                          type="button"
                          onClick={() => onChangeTextProp('strokeWidth', 0)}
                          className="text-cyan-400 hover:text-cyan-300 underline"
                        >
                          Reset
                        </button>
                      )}
                    </div>
                  </div>
                  <input
                    type="range"
                    min={0}
                    max={3.0}
                    step={0.1}
                    value={extraStroke}
                    onChange={(e) => onChangeTextProp('strokeWidth', parseFloat(e.target.value))}
                    className="w-full accent-cyan-500 h-1 bg-slate-800 rounded-lg cursor-pointer"
                  />
                </div>
              </>
            );
          })()}
        </div>

        {/* Alignment */}
        <div>
          <label className="text-[11px] font-semibold text-slate-400 mb-1 block">Alignment</label>
          <div className="grid grid-cols-3 gap-1 bg-slate-800/80 p-1 rounded-lg border border-slate-700/80">
            {['left', 'center', 'right'].map((align) => (
              <button
                key={align}
                type="button"
                onClick={() => onChangeTextProp('textAlign', align)}
                className={`py-1 rounded flex items-center justify-center transition-colors ${
                  activeText.textAlign === align
                    ? 'bg-cyan-500 text-white shadow-sm'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {align === 'left' && <AlignLeft className="w-3.5 h-3.5" />}
                {align === 'center' && <AlignCenter className="w-3.5 h-3.5" />}
                {align === 'right' && <AlignRight className="w-3.5 h-3.5" />}
              </button>
            ))}
          </div>
        </div>

        {/* Text Color (Opens Canva Color Drawer) */}
        <div>
          <div className="flex items-center justify-between mb-1.5">
            <label className="text-[11px] font-semibold text-slate-400">Text Color</label>
            <span className="text-[10px] font-mono text-slate-400 uppercase">{activeText.fill}</span>
          </div>
          <button
            type="button"
            onClick={onOpenColorPanel}
            className="w-full flex items-center justify-between px-2.5 py-2 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-750 hover:border-cyan-500/70 transition-colors mb-2"
          >
            <div className="flex items-center gap-2.5">
              <span
                className="w-5 h-5 rounded-full border border-slate-500 shadow-inner"
                style={{ backgroundColor: activeText.fill }}
              />
              <span className="text-xs font-mono text-white uppercase">{activeText.fill}</span>
            </div>
            <span
              className="w-5 h-5 rounded-full p-[1.5px] flex items-center justify-center"
              style={{
                background:
                  'conic-gradient(from 0deg, #ef4444, #f59e0b, #10b981, #06b6d4, #3b82f6, #8b5cf6, #ec4899, #ef4444)',
              }}
            >
              <span className="w-full h-full rounded-full bg-slate-900 flex items-center justify-center text-[10px] text-white font-bold">
                +
              </span>
            </span>
          </button>
          <div className="grid grid-cols-6 gap-1.5">
            {PRESET_COLORS.map((c) => (
              <button
                key={c}
                type="button"
                onClick={() => onChangeTextProp('fill', c)}
                style={{ backgroundColor: c }}
                className={`w-6 h-6 rounded-md border transition-transform ${
                  activeText.fill.toLowerCase() === c.toLowerCase()
                    ? 'border-cyan-400 scale-110 shadow-sm shadow-cyan-400/30'
                    : 'border-slate-700 hover:scale-105'
                }`}
              />
            ))}
          </div>
        </div>

        {/* Letter Spacing */}
        <div>
          <div className="flex items-center justify-between text-[11px] font-semibold text-slate-400 mb-1">
            <span>Character Spacing</span>
            <span>{activeText.charSpacing || 0}</span>
          </div>
          <input
            type="range"
            min={-50}
            max={300}
            value={activeText.charSpacing || 0}
            onChange={(e) => onChangeTextProp('charSpacing', parseInt(e.target.value))}
            className="w-full accent-cyan-500 h-1 bg-slate-800 rounded-lg cursor-pointer"
          />
        </div>
      </div>

      {/* Center & Layer Arrange */}
      <div className="pt-3 border-t border-slate-800 mt-4 space-y-3">
        <div>
          <label className="text-[11px] font-semibold text-slate-400 mb-1.5 block">Snap to Axis Center</label>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={onCenterHorizontal}
              className="flex items-center justify-center gap-1.5 px-2 py-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 hover:bg-cyan-500/20 text-xs text-cyan-300 transition-colors"
            >
              <AlignHorizontalJustifyCenter className="w-3.5 h-3.5" />
              <span>Center X</span>
            </button>
            <button
              type="button"
              onClick={onCenterVertical}
              className="flex items-center justify-center gap-1.5 px-2 py-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 hover:bg-cyan-500/20 text-xs text-cyan-300 transition-colors"
            >
              <AlignVerticalJustifyCenter className="w-3.5 h-3.5" />
              <span>Center Y</span>
            </button>
          </div>
        </div>

        <div>
          <label className="text-[11px] font-semibold text-slate-400 mb-1.5 block">Arrange Order</label>
          <div className="grid grid-cols-2 gap-2">
            <button
              type="button"
              onClick={onBringForward}
              className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 transition-colors"
            >
              <ArrowUp className="w-3.5 h-3.5" />
              <span>Forward</span>
            </button>
            <button
              type="button"
              onClick={onSendBackward}
              className="flex items-center justify-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-700 bg-slate-800 hover:bg-slate-700 text-xs text-slate-300 transition-colors"
            >
              <ArrowDown className="w-3.5 h-3.5" />
              <span>Backward</span>
            </button>
          </div>
        </div>
      </div>
    </aside>
  );
};
