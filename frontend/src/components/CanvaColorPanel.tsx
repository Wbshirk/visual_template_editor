import React, { useMemo, useState, useEffect } from 'react';
import { HexColorPicker } from 'react-colorful';
import { ArrowLeft, X, Search, Pipette, Plus } from 'lucide-react';

interface NamedSwatch {
  hex: string;
  name: string;
}

const DEFAULT_SOLIDS: NamedSwatch[] = [
  // Neutrals row
  { hex: '#000000', name: 'black pure dark' },
  { hex: '#545454', name: 'charcoal dark gray grey' },
  { hex: '#737373', name: 'gray grey medium' },
  { hex: '#a6a6a6', name: 'silver light gray grey' },
  { hex: '#d9d9d9', name: 'pale gray grey border' },
  { hex: '#ffffff', name: 'white pure light' },
  // Reds / Warm Browns / Pinks
  { hex: '#ff3131', name: 'red bright' },
  { hex: '#ff5757', name: 'coral red' },
  { hex: '#ff66c4', name: 'pink magenta' },
  { hex: '#cb6ce6', name: 'purple lavender orchid' },
  { hex: '#8c52ff', name: 'violet purple' },
  { hex: '#5e17eb', name: 'deep purple indigo' },
  // Blues / Cyans
  { hex: '#0097b2', name: 'teal dark cyan' },
  { hex: '#0cc0df', name: 'cyan turquoise aqua' },
  { hex: '#5ce1e6', name: 'light cyan sky aqua' },
  { hex: '#38b6ff', name: 'sky blue' },
  { hex: '#5271ff', name: 'blue cobalt indigo' },
  { hex: '#004aad', name: 'navy dark blue royal' },
  // Greens
  { hex: '#00bf63', name: 'green emerald' },
  { hex: '#7ed957', name: 'lime bright green' },
  { hex: '#c1ff72', name: 'mint pastel green' },
  { hex: '#ffde59', name: 'yellow gold sunny' },
  { hex: '#ffbd59', name: 'amber gold orange' },
  { hex: '#ff914d', name: 'orange warm' },
  // Rich earth / document inks
  { hex: '#4f312e', name: 'brown espresso dark ink chocolate' },
  { hex: '#7b4b3a', name: 'brown leather tan rust' },
  { hex: '#a47e3b', name: 'bronze gold ochre' },
  { hex: '#1e293b', name: 'slate dark navy ink' },
  { hex: '#334155', name: 'slate gray dark' },
  { hex: '#f8fafc', name: 'off white cream paper' },
];

interface Props {
  activeColor: string;
  designColors: string[];
  photoColors: string[];
  photoThumbUrl?: string | null;
  isLoupeActive: boolean;
  onChangeColor: (hex: string) => void;
  onActivateEyedropper: () => void;
  onClose: () => void;
}

function normalizeHex(input: string): string {
  const cleaned = input.trim();
  if (/^#[0-9a-fA-F]{6}$/.test(cleaned)) return cleaned.toLowerCase();
  if (/^[0-9a-fA-F]{6}$/.test(cleaned)) return `#${cleaned.toLowerCase()}`;
  return cleaned;
}

export const CanvaColorPanel: React.FC<Props> = ({
  activeColor,
  designColors,
  photoColors,
  photoThumbUrl,
  isLoupeActive,
  onChangeColor,
  onActivateEyedropper,
  onClose,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [showSpectrum, setShowSpectrum] = useState(false);
  const [hexDraft, setHexDraft] = useState(activeColor.toUpperCase());

  useEffect(() => {
    setHexDraft(activeColor.toUpperCase());
  }, [activeColor]);

  const query = searchQuery.trim().toLowerCase();

  const filteredSolids = useMemo(() => {
    if (!query) return DEFAULT_SOLIDS;
    return DEFAULT_SOLIDS.filter(
      (s) => s.name.includes(query) || s.hex.toLowerCase().includes(query)
    );
  }, [query]);

  const filteredDesignColors = useMemo(() => {
    const uniq = Array.from(new Set(designColors.map((c) => normalizeHex(c))));
    if (!query) return uniq;
    return uniq.filter((c) => c.includes(query));
  }, [designColors, query]);

  const filteredPhotoColors = useMemo(() => {
    const uniq = Array.from(new Set(photoColors.map((c) => normalizeHex(c))));
    if (!query) return uniq;
    return uniq.filter((c) => c.includes(query));
  }, [photoColors, query]);

  const handleHexInput = (val: string) => {
    setHexDraft(val.toUpperCase());
    const withHash = val.startsWith('#') ? val : `#${val}`;
    if (/^#[0-9a-fA-F]{6}$/.test(withHash)) {
      onChangeColor(withHash.toLowerCase());
    }
  };

  return (
    <aside className="w-64 bg-slate-900 border-l border-slate-800 select-none overflow-y-auto z-20 flex flex-col">
      {/* Canva-style Panel Header */}
      <div className="flex items-center justify-between px-4 py-3 border-b border-slate-800 sticky top-0 bg-slate-900/95 backdrop-blur-sm z-10">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={onClose}
            title="Back to Text Typography"
            className="p-1 rounded-md text-slate-300 hover:text-white hover:bg-slate-800 transition-colors"
          >
            <ArrowLeft className="w-4 h-4" />
          </button>
          <span className="text-sm font-bold text-white tracking-tight">Color</span>
        </div>
        <button
          type="button"
          onClick={onClose}
          title="Close Color Panel"
          className="p-1 rounded-md text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      <div className="p-4 space-y-5">
        {/* Search Input */}
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-2.5 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder='Try "blue" or "#00c4cc"'
            className="w-full pl-8 pr-3 py-2 text-xs rounded-lg border border-slate-700 bg-slate-950/70 text-white placeholder-slate-500 focus:outline-none focus:border-cyan-500"
          />
        </div>

        {/* Colors in this design */}
        <div>
          <div className="flex items-center justify-between mb-2.5">
            <span className="text-xs font-semibold text-slate-200">Colors in this design</span>
            <span className="text-[10px] font-mono text-slate-400 uppercase">{activeColor}</span>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Rainbow + Add Custom Color button */}
            <button
              type="button"
              onClick={() => setShowSpectrum((v) => !v)}
              title="Pick custom color (Spectrum & HEX)"
              className={`w-8 h-8 rounded-full p-[2px] transition-transform hover:scale-105 ${
                showSpectrum ? 'ring-2 ring-cyan-400 ring-offset-2 ring-offset-slate-900' : ''
              }`}
              style={{
                background:
                  'conic-gradient(from 0deg, #ef4444, #f59e0b, #10b981, #06b6d4, #3b82f6, #8b5cf6, #ec4899, #ef4444)',
              }}
            >
              <div className="w-full h-full rounded-full bg-slate-900 flex items-center justify-center text-white">
                <Plus className="w-4 h-4" />
              </div>
            </button>

            {/* Standalone Eyedropper / Canvas Loupe button */}
            <button
              type="button"
              onClick={onActivateEyedropper}
              title="Pick color from card / screen"
              className={`w-8 h-8 rounded-full border flex items-center justify-center transition-all hover:scale-105 ${
                isLoupeActive
                  ? 'bg-cyan-500 text-white border-cyan-400 ring-2 ring-cyan-400/50'
                  : 'bg-slate-800 text-slate-200 border-slate-600 hover:bg-slate-700'
              }`}
            >
              <Pipette className="w-3.5 h-3.5" />
            </button>

            {filteredDesignColors.map((hex) => {
              const isSelected = hex.toLowerCase() === activeColor.toLowerCase();
              return (
                <button
                  key={`design-${hex}`}
                  type="button"
                  title={hex.toUpperCase()}
                  onClick={() => onChangeColor(hex)}
                  style={{ backgroundColor: hex }}
                  className={`w-8 h-8 rounded-full border transition-transform hover:scale-105 ${
                    isSelected
                      ? 'border-white ring-2 ring-cyan-400 ring-offset-1 ring-offset-slate-900 scale-105'
                      : 'border-slate-600/80'
                  }`}
                />
              );
            })}
          </div>

          {/* Inline Canva HSV Spectrum Popover (react-colorful) */}
          {showSpectrum && (
            <div className="mt-3 p-3 rounded-xl bg-slate-800/95 border border-slate-700 shadow-xl space-y-3 canva-colorful-wrapper">
              <HexColorPicker
                color={activeColor}
                onChange={(newHex) => onChangeColor(newHex)}
                style={{ width: '100%', height: '148px' }}
              />
              <div className="flex items-center gap-2">
                <div className="flex items-center gap-2 flex-1 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 focus-within:border-cyan-500">
                  <span
                    className="w-4 h-4 rounded-full border border-slate-600 shrink-0"
                    style={{ backgroundColor: activeColor }}
                  />
                  <input
                    type="text"
                    value={hexDraft}
                    onChange={(e) => handleHexInput(e.target.value)}
                    maxLength={7}
                    className="w-full bg-transparent text-xs font-mono text-white focus:outline-none uppercase"
                  />
                </div>
                <button
                  type="button"
                  onClick={onActivateEyedropper}
                  title="Pick color from card / screen"
                  className={`p-2 rounded-lg border transition-colors ${
                    isLoupeActive
                      ? 'bg-cyan-500 text-white border-cyan-400'
                      : 'bg-slate-900 text-slate-200 border-slate-700 hover:bg-slate-700'
                  }`}
                >
                  <Pipette className="w-3.5 h-3.5" />
                </button>
              </div>
            </div>
          )}
        </div>

        {/* Photo Colors */}
        {filteredPhotoColors.length > 0 && (
          <div>
            <div className="flex items-center gap-1.5 mb-2.5">
              <span className="text-xs font-semibold text-slate-200">Photo colors</span>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              {photoThumbUrl && (
                <div
                  className="w-8 h-8 rounded-md overflow-hidden border border-slate-700 shrink-0"
                  title="Uploaded card palette"
                >
                  <img src={photoThumbUrl} alt="Card" className="w-full h-full object-cover" />
                </div>
              )}
              {filteredPhotoColors.map((hex) => {
                const isSelected = hex.toLowerCase() === activeColor.toLowerCase();
                return (
                  <button
                    key={`photo-${hex}`}
                    type="button"
                    title={hex.toUpperCase()}
                    onClick={() => onChangeColor(hex)}
                    style={{ backgroundColor: hex }}
                    className={`w-8 h-8 rounded-full border transition-transform hover:scale-105 ${
                      isSelected
                        ? 'border-white ring-2 ring-cyan-400 ring-offset-1 ring-offset-slate-900 scale-105'
                        : 'border-slate-600/80'
                    }`}
                  />
                );
              })}
            </div>
          </div>
        )}

        {/* Default solid colors */}
        <div>
          <div className="flex items-center justify-between mb-2.5">
            <span className="text-xs font-semibold text-slate-200">Default solid colors</span>
            {searchQuery && (
              <span className="text-[10px] text-slate-400">{filteredSolids.length} match</span>
            )}
          </div>
          <div className="grid grid-cols-6 gap-2">
            {filteredSolids.map((swatch) => {
              const isSelected = swatch.hex.toLowerCase() === activeColor.toLowerCase();
              return (
                <button
                  key={swatch.hex}
                  type="button"
                  title={`${swatch.hex.toUpperCase()} (${swatch.name.split(' ')[0]})`}
                  onClick={() => onChangeColor(swatch.hex)}
                  style={{ backgroundColor: swatch.hex }}
                  className={`w-8 h-8 rounded-full border transition-transform hover:scale-110 ${
                    isSelected
                      ? 'border-white ring-2 ring-cyan-400 ring-offset-1 ring-offset-slate-900 scale-110'
                      : 'border-slate-700'
                  }`}
                />
              );
            })}
          </div>
        </div>
      </div>
    </aside>
  );
};
