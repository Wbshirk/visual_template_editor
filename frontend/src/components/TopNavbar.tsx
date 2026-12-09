import React, { useRef } from 'react';
import {
  Upload, FileCode, Image as ImageIcon,
  ZoomIn, ZoomOut, CheckCircle2,
  Loader2, Printer, Crosshair
} from 'lucide-react';

interface Props {
  onUploadImage: (file: File) => void;
  onExportPNG: () => void;
  onExportPDF: () => void;
  onExportSVG: () => void;
  onZoomIn: () => void;
  onZoomOut: () => void;
  onZoomReset: () => void;
  zoomLevel: number;
  statusMessage: string;
  isLoading: boolean;
  hasImage: boolean;
  showCenterGuides: boolean;
  onToggleCenterGuides: () => void;
}

export const TopNavbar: React.FC<Props> = ({
  onUploadImage,
  onExportPNG,
  onExportPDF,
  onExportSVG,
  onZoomIn,
  onZoomOut,
  onZoomReset,
  zoomLevel,
  statusMessage,
  isLoading,
  hasImage,
  showCenterGuides,
  onToggleCenterGuides,
}) => {
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      onUploadImage(e.target.files[0]);
    }
  };

  return (
    <header className="h-14 bg-slate-900 border-b border-slate-800 px-4 flex items-center justify-between z-20 select-none">
      {/* Brand & Document Info */}
      <div className="flex items-center gap-3">
        <div className="flex items-center gap-2">
          <span className="font-bold text-white text-sm tracking-wide">VisualStudio</span>
        </div>

        <div className="h-4 w-px bg-slate-700 mx-2" />

        {/* Upload Button */}
        <input
          type="file"
          ref={fileInputRef}
          onChange={handleFileChange}
          accept="image/*"
          className="hidden"
        />
        <button
          onClick={() => fileInputRef.current?.click()}
          className="flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 transition-colors border border-slate-700"
        >
          <Upload className="w-3.5 h-3.5 text-cyan-400" />
          <span>Upload Image / Card</span>
        </button>

        {/* Status Badge */}
        {statusMessage && (
          <div className="flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-800/80 border border-slate-700/60 text-xs text-slate-300">
            {isLoading ? (
              <Loader2 className="w-3 h-3 text-cyan-400 animate-spin" />
            ) : (
              <CheckCircle2 className="w-3 h-3 text-emerald-400" />
            )}
            <span>{statusMessage}</span>
          </div>
        )}
      </div>

      {/* Center: Zoom & Center Crosshair Controls */}
      {hasImage && (
        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1 bg-slate-800/90 border border-slate-700 rounded-lg p-0.5">
            <button
              onClick={onZoomOut}
              title="Zoom Out"
              className="p-1.5 hover:bg-slate-700 text-slate-300 rounded transition-colors"
            >
              <ZoomOut className="w-3.5 h-3.5" />
            </button>
            <button
              onClick={onZoomReset}
              title="Fit to Screen"
              className="px-2 py-0.5 text-xs text-slate-300 font-mono hover:text-white"
            >
              {Math.round(zoomLevel * 100)}%
            </button>
            <button
              onClick={onZoomIn}
              title="Zoom In"
              className="p-1.5 hover:bg-slate-700 text-slate-300 rounded transition-colors"
            >
              <ZoomIn className="w-3.5 h-3.5" />
            </button>
          </div>

          <button
            onClick={onToggleCenterGuides}
            title="Toggle persistent center X/Y crosshair lines (snap is always active)"
            className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border transition-colors ${
              showCenterGuides
                ? 'bg-cyan-500/20 border-cyan-500/50 text-cyan-300'
                : 'bg-slate-800/90 border-slate-700 text-slate-300 hover:bg-slate-700'
            }`}
          >
            <Crosshair className="w-3.5 h-3.5" />
            <span className="hidden lg:inline">Center Aim</span>
          </button>
        </div>
      )}

      {/* Right: Export Actions */}
      <div className="flex items-center gap-2">
        <button
          onClick={onExportSVG}
          disabled={!hasImage}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition-colors border border-slate-700"
          title="Download layered SVG"
        >
          <FileCode className="w-3.5 h-3.5 text-emerald-400" />
          <span>SVG</span>
        </button>

        <button
          onClick={onExportPNG}
          disabled={!hasImage}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 disabled:opacity-40 disabled:cursor-not-allowed transition-colors border border-slate-700"
          title="Download PNG image"
        >
          <ImageIcon className="w-3.5 h-3.5 text-blue-400" />
          <span>PNG</span>
        </button>

        <button
          onClick={onExportPDF}
          disabled={!hasImage}
          className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-xs font-semibold text-white disabled:opacity-40 disabled:cursor-not-allowed shadow-md shadow-cyan-600/20 transition-all"
          title="Export Print-Ready PDF"
        >
          <Printer className="w-3.5 h-3.5" />
          <span>Print / PDF</span>
        </button>
      </div>
    </header>
  );
};
