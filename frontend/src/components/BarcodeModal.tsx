import React, { useState, useEffect } from 'react';
import { X, QrCode, Barcode as BarcodeIcon, Loader2, Check, RefreshCw } from 'lucide-react';
import { generateBarcode, generateQR } from '../services/api';

interface Props {
  isOpen: boolean;
  onClose: () => void;
  onInsertBarcode: (dataUrl: string, type: string, rawText: string) => void;
  initialPayload?: string;
  initialType?: 'code128' | 'code39' | 'qr';
  onSyncCanvasText?: () => string;
}

export const BarcodeModal: React.FC<Props> = ({
  isOpen,
  onClose,
  onInsertBarcode,
  initialPayload,
  initialType,
  onSyncCanvasText,
}) => {
  const [codeType, setCodeType] = useState<'code128' | 'code39' | 'qr'>('code128');
  const [payload, setPayload] = useState('HIKING-CLUB-2026-89412');
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    if (isOpen && initialPayload) {
      setPayload(initialPayload);
    }
    if (isOpen && initialType) {
      setCodeType(initialType);
    }
  }, [isOpen, initialPayload, initialType]);

  // Auto-refresh preview on debounce
  useEffect(() => {
    if (!isOpen || !payload.trim()) return;

    const timer = setTimeout(async () => {
      setIsLoading(true);
      setError(null);
      try {
        if (codeType === 'qr') {
          const res = await generateQR(payload);
          if (res.success) setPreviewUrl(res.data_url);
          else setError(res.error || 'Failed to generate QR code');
        } else {
          const res = await generateBarcode(payload, codeType);
          if (res.success) setPreviewUrl(res.data_url);
          else setError(res.error || 'Failed to generate 1D barcode');
        }
      } catch (err: any) {
        setError(err.message || 'Generation error');
      } finally {
        setIsLoading(false);
      }
    }, 300);

    return () => clearTimeout(timer);
  }, [codeType, payload, isOpen]);

  if (!isOpen) return null;

  const handleInsert = () => {
    if (previewUrl) {
      onInsertBarcode(previewUrl, codeType, payload);
      onClose();
    }
  };

  return (
    <div className="fixed inset-0 bg-black/70 backdrop-blur-sm flex items-center justify-center z-50 p-4">
      <div className="bg-slate-900 border border-slate-800 rounded-2xl w-full max-w-md shadow-2xl overflow-hidden flex flex-col">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-800 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <div className="w-8 h-8 rounded-lg bg-amber-500/10 border border-amber-500/20 flex items-center justify-center text-amber-400">
              <QrCode className="w-4 h-4" />
            </div>
            <div>
              <h3 className="text-sm font-bold text-white">Generate Scannable Barcode / QR</h3>
              <p className="text-[11px] text-slate-400">Embed verified scannable codes into cards & templates</p>
            </div>
          </div>
          <button
            onClick={onClose}
            className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Body */}
        <div className="p-5 space-y-4">
          {/* Format Selector */}
          <div>
            <label className="text-xs font-semibold text-slate-300 mb-1.5 block">
              Barcode Symbology
            </label>
            <div className="grid grid-cols-3 gap-2">
              <button
                type="button"
                onClick={() => setCodeType('code128')}
                className={`flex flex-col items-center gap-1 p-2 rounded-xl border text-xs font-medium transition-all ${
                  codeType === 'code128'
                    ? 'bg-amber-500/10 border-amber-500 text-amber-400'
                    : 'bg-slate-800/40 border-slate-700/60 text-slate-400 hover:text-slate-200'
                }`}
              >
                <BarcodeIcon className="w-5 h-5" />
                <span>Code 128 (1D)</span>
              </button>

              <button
                type="button"
                onClick={() => setCodeType('code39')}
                className={`flex flex-col items-center gap-1 p-2 rounded-xl border text-xs font-medium transition-all ${
                  codeType === 'code39'
                    ? 'bg-amber-500/10 border-amber-500 text-amber-400'
                    : 'bg-slate-800/40 border-slate-700/60 text-slate-400 hover:text-slate-200'
                }`}
              >
                <BarcodeIcon className="w-5 h-5" />
                <span>Code 39 (1D)</span>
              </button>

              <button
                type="button"
                onClick={() => setCodeType('qr')}
                className={`flex flex-col items-center gap-1 p-2 rounded-xl border text-xs font-medium transition-all ${
                  codeType === 'qr'
                    ? 'bg-amber-500/10 border-amber-500 text-amber-400'
                    : 'bg-slate-800/40 border-slate-700/60 text-slate-400 hover:text-slate-200'
                }`}
              >
                <QrCode className="w-5 h-5" />
                <span>QR Code (2D)</span>
              </button>
            </div>
          </div>

          {/* Payload Input */}
          <div>
            <div className="flex items-center justify-between mb-1.5">
              <label className="text-xs font-semibold text-slate-300">
                Encoded Data Payload
              </label>
              {onSyncCanvasText && (
                <button
                  type="button"
                  onClick={() => {
                    const synced = onSyncCanvasText();
                    if (synced) setPayload(synced);
                  }}
                  className="flex items-center gap-1 text-[10px] font-semibold text-cyan-400 hover:text-cyan-300 transition-colors"
                  title="Pull all current text from the card/image into this barcode"
                >
                  <RefreshCw className="w-3 h-3" />
                  <span>Sync from Card Text</span>
                </button>
              )}
            </div>
            {codeType === 'qr' ? (
              <textarea
                rows={3}
                value={payload}
                onChange={(e) => setPayload(e.target.value)}
                placeholder="Name: John Doe&#10;Member ID: HK-9812&#10;Club: Alpine Hikers"
                className="w-full px-3 py-2 text-xs rounded-xl border border-slate-700 bg-slate-800 text-white focus:outline-none focus:border-amber-500 resize-none font-mono"
              />
            ) : (
              <input
                type="text"
                value={payload}
                onChange={(e) => setPayload(e.target.value)}
                placeholder="e.g. HIKING-CLUB-2026-89412"
                className="w-full px-3 py-2 text-xs rounded-xl border border-slate-700 bg-slate-800 text-white focus:outline-none focus:border-amber-500 font-mono"
              />
            )}
            <p className="text-[10px] text-slate-500 mt-1">
              When scanned with a phone camera, this exact data will be read and displayed.
            </p>
          </div>

          {/* Live Preview Box */}
          <div>
            <label className="text-xs font-semibold text-slate-300 mb-1.5 block">
              Live Scannable Preview
            </label>
            <div className="h-32 bg-white rounded-xl flex items-center justify-center p-3 border border-slate-200 shadow-inner overflow-hidden">
              {isLoading ? (
                <Loader2 className="w-6 h-6 text-slate-400 animate-spin" />
              ) : error ? (
                <span className="text-xs text-red-500 font-medium">{error}</span>
              ) : previewUrl ? (
                <img
                  src={previewUrl}
                  alt="Barcode preview"
                  className="max-h-full max-w-full object-contain"
                />
              ) : (
                <span className="text-xs text-slate-400">Enter payload to preview</span>
              )}
            </div>
          </div>
        </div>

        {/* Footer */}
        <div className="px-5 py-3 border-t border-slate-800 bg-slate-950/50 flex items-center justify-end gap-2">
          <button
            onClick={onClose}
            className="px-3 py-1.5 rounded-lg text-xs font-medium text-slate-300 hover:bg-slate-800 transition-colors"
          >
            Cancel
          </button>
          <button
            disabled={!previewUrl || isLoading}
            onClick={handleInsert}
            className="flex items-center gap-1.5 px-4 py-1.5 rounded-lg bg-amber-500 hover:bg-amber-400 text-slate-950 font-semibold text-xs transition-all shadow-md shadow-amber-500/20 disabled:opacity-40"
          >
            <Check className="w-3.5 h-3.5" />
            <span>Insert on Canvas</span>
          </button>
        </div>
      </div>
    </div>
  );
};
