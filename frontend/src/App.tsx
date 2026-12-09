import { useEffect, useRef, useState, useCallback } from 'react';
import {
  Canvas,
  FabricImage,
  IText,
  Rect,
  Polyline,
  Line,
  Point,
  FabricObject,
  config,
} from 'fabric';
import { jsPDF } from 'jspdf';
import { extractColors } from 'extract-colors';
import {
  Upload,
  Sparkles,
  Eraser,
  Type,
  Wand2,
  QrCode,
  ScanLine,
  Trash2,
  Layers,
  Undo2,
  UserPlus,
  Check,
  AlertCircle,
  AlignHorizontalJustifyCenter,
  AlignVerticalJustifyCenter,
} from 'lucide-react';
import { TopNavbar } from './components/TopNavbar';
import { ToolSidebar, type ActiveTool, type LassoMode } from './components/ToolSidebar';
import { TextPropertiesPanel } from './components/TextPropertiesPanel';
import { CanvaColorPanel } from './components/CanvaColorPanel';
import { BarcodeModal } from './components/BarcodeModal';
import { ensureGoogleFontLoaded } from './utils/googleFonts';
import {
  detectOCR,
  inpaintErase,
  segmentClick,
  segmentLasso,
  removeBackground,
  scanBarcode,
  type OCRBlock,
  type FontCandidate,
  type SegmentResponse,
} from './services/api';

// Raise Fabric v7 cache/texture ceilings so large high-res documents never blank out
config.configure({
  perfLimitSizeTotal: 32_000_000,
  maxCacheSideLimit: 8192,
  textureSize: 8192,
});

// Synchronous data-URL to Blob converter avoids Chromium fetch() limits on large PNG data URLs
async function dataUrlToBlob(dataUrl: string): Promise<Blob> {
  if (!dataUrl.startsWith('data:')) {
    const res = await fetch(dataUrl);
    return res.blob();
  }
  const commaIdx = dataUrl.indexOf(',');
  const header = dataUrl.slice(0, commaIdx);
  const b64 = dataUrl.slice(commaIdx + 1);
  const mimeMatch = header.match(/:(.*?);/);
  const mime = mimeMatch ? mimeMatch[1] : 'image/png';
  const binStr = atob(b64);
  const len = binStr.length;
  const bytes = new Uint8Array(len);
  for (let i = 0; i < len; i++) {
    bytes[i] = binStr.charCodeAt(i);
  }
  return new Blob([bytes], { type: mime });
}

export interface OCRTextMeta {
  bbox: [number, number, number, number];
  inkHeight: number;
  isCenteredOnCard: boolean;
  angle: number;
  aiPick: { fontFamily: string; fontWeight: string; fontStyle: 'normal' | 'italic' };
  fontCandidates: FontCandidate[];
  colorCandidates: string[];
  originalPatchDataUrl: string | null;
  originalPatchRect: [number, number, number, number];
}

interface TaggedFabricObject extends FabricObject {
  customKind?:
    | 'ocr-box'
    | 'sam-box'
    | 'erase-draft'
    | 'lasso-draft'
    | 'guide-line'
    | 'snap-guide'
    | 'user-text'
    | 'user-image'
    | 'user-barcode';
  ocrBlock?: OCRBlock;
  ocrMeta?: OCRTextMeta;
}

export function App() {
  const canvasContainerRef = useRef<HTMLDivElement>(null);
  const canvasElRef = useRef<HTMLCanvasElement>(null);
  const fabricRef = useRef<Canvas | null>(null);
  const replacePhotoInputRef = useRef<HTMLInputElement>(null);
  const emptyUploadInputRef = useRef<HTMLInputElement>(null);

  // Core document state (always stored at 100% native image resolution)
  const [baseDataUrl, setBaseDataUrl] = useState<string | null>(null);
  const [baseHistory, setBaseHistory] = useState<string[]>([]);
  const [imageSize, setImageSize] = useState<{ width: number; height: number }>({ width: 0, height: 0 });
  const [zoom, setZoom] = useState<number>(1);
  const [showCenterGuides, setShowCenterGuides] = useState<boolean>(true);
  const [isPanningUI, setIsPanningUI] = useState<boolean>(false);

  // Tool & UI state
  const [activeTool, setActiveTool] = useState<ActiveTool>('select');
  const [samMode, setSamMode] = useState<LassoMode>('smart');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [statusMessage, setStatusMessage] = useState<string>('Ready — Upload an image to start');
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  // Detection & selection state
  const [ocrBlocks, setOcrBlocks] = useState<OCRBlock[]>([]);
  const [selectedOcrId, setSelectedOcrId] = useState<string | null>(null);
  const [segmentedObject, setSegmentedObject] = useState<SegmentResponse | null>(null);
  const [scannedCodes, setScannedCodes] = useState<{ type: string; data: string }[]>([]);

  // Barcode modal state
  const [isBarcodeModalOpen, setIsBarcodeModalOpen] = useState<boolean>(false);
  const [barcodeInitPayload, setBarcodeInitPayload] = useState<string | undefined>(undefined);
  const [barcodeInitType, setBarcodeInitType] = useState<'code128' | 'code39' | 'qr' | undefined>(undefined);

  // Active selected Fabric IText properties
  const [activeTextProps, setActiveTextProps] = useState<{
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
  } | null>(null);
  const [hasSelectedLayer, setHasSelectedLayer] = useState<boolean>(false);
  const [activeTextMeta, setActiveTextMeta] = useState<OCRTextMeta | null>(null);
  const [lockOriginalBounds, setLockOriginalBounds] = useState<boolean>(true);
  const [isPeekingOriginal, setIsPeekingOriginal] = useState<boolean>(false);
  const committedStyleSnapshotRef = useRef<{
    fontFamily: string;
    fontWeight: string;
    fontStyle: string;
    fontSize: number;
    charSpacing: number;
    strokeWidth: number;
    stroke: string | null;
    scaleX: number;
    scaleY: number;
    left: number;
    top: number;
  } | null>(null);
  const hoverCandidateKeyRef = useRef<string | null>(null);

  // Canva-style color drawer, extracted photo colors & pixel loupe state
  const [isColorPanelOpen, setIsColorPanelOpen] = useState<boolean>(false);
  const [photoColors, setPhotoColors] = useState<string[]>([]);
  const [customColors, setCustomColors] = useState<string[]>([]);
  const [isLoupeActive, setIsLoupeActive] = useState<boolean>(false);
  const [loupePreview, setLoupePreview] = useState<{
    clientX: number;
    clientY: number;
    imgX: number;
    imgY: number;
    hex: string;
    patch: string[];
  } | null>(null);
  const baseSamplerCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const canvasWrapperRef = useRef<HTMLDivElement>(null);

  // Keep latest refs for event handlers
  const activeToolRef = useRef<ActiveTool>(activeTool);
  activeToolRef.current = activeTool;
  const samModeRef = useRef<LassoMode>(samMode);
  samModeRef.current = samMode;
  const baseDataUrlRef = useRef<string | null>(baseDataUrl);
  baseDataUrlRef.current = baseDataUrl;
  const zoomRef = useRef<number>(zoom);
  zoomRef.current = zoom;
  const imageSizeRef = useRef(imageSize);
  imageSizeRef.current = imageSize;
  const showCenterGuidesRef = useRef(showCenterGuides);
  showCenterGuidesRef.current = showCenterGuides;

  // Panning state refs (Right-mouse hold OR Space+Drag OR Middle-mouse)
  const isPanningRef = useRef<boolean>(false);
  const isSpaceHeldRef = useRef<boolean>(false);
  const panOriginRef = useRef<{ x: number; y: number; scrollLeft: number; scrollTop: number }>({
    x: 0,
    y: 0,
    scrollLeft: 0,
    scrollTop: 0,
  });

  // Sync active IText properties to right-hand panel
  const syncSelectedObjectProps = useCallback((obj?: FabricObject | null) => {
    if (!obj) {
      setActiveTextProps(null);
      setActiveTextMeta(null);
      setHasSelectedLayer(false);
      setIsColorPanelOpen(false);
      setIsLoupeActive(false);
      setIsPeekingOriginal(false);
      committedStyleSnapshotRef.current = null;
      return;
    }

    const tagged = obj as TaggedFabricObject;
    if (tagged.customKind === 'ocr-box' && tagged.ocrBlock) {
      setSelectedOcrId(tagged.ocrBlock.id);
      setActiveTextProps(null);
      setActiveTextMeta(null);
      setHasSelectedLayer(false);
      return;
    }

    setHasSelectedLayer(
      tagged.customKind !== 'sam-box' &&
      tagged.customKind !== 'erase-draft' &&
      tagged.customKind !== 'lasso-draft' &&
      tagged.customKind !== 'guide-line' &&
      tagged.customKind !== 'snap-guide'
    );

    if (obj instanceof IText) {
      setActiveTextMeta(tagged.ocrMeta || null);
      setActiveTextProps({
        text: obj.text || '',
        fontFamily: obj.fontFamily || 'Montserrat',
        fontSize: (obj.fontSize || 24) * (obj.scaleY || 1),
        fill: typeof obj.fill === 'string' ? obj.fill : '#000000',
        fontWeight: String(obj.fontWeight || 'normal'),
        fontStyle: String(obj.fontStyle || 'normal'),
        underline: Boolean(obj.underline),
        textAlign: obj.textAlign || 'left',
        charSpacing: obj.charSpacing || 0,
        strokeWidth: Math.round((obj.strokeWidth || 0) * 10) / 10,
        opacity: obj.opacity ?? 1,
      });
    } else {
      setActiveTextProps(null);
      setActiveTextMeta(null);
    }
  }, []);

  // Clear temporary overlay shapes
  const clearCanvasOverlays = useCallback(
    (kind?: 'ocr-box' | 'sam-box' | 'erase-draft' | 'lasso-draft' | 'guide-line' | 'snap-guide') => {
      const canvas = fabricRef.current;
      if (!canvas) return;
      const toRemove = canvas.getObjects().filter((o) => {
        const t = o as TaggedFabricObject;
        if (kind) return t.customKind === kind;
        return (
          t.customKind === 'ocr-box' ||
          t.customKind === 'sam-box' ||
          t.customKind === 'erase-draft' ||
          t.customKind === 'lasso-draft'
        );
      });
      toRemove.forEach((o) => canvas.remove(o));
      canvas.renderAll();
    },
    []
  );

  // Draw or clear persistent X/Y center crosshair lines
  const syncCenterGuideLines = useCallback((w: number, h: number, show: boolean) => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    canvas
      .getObjects()
      .filter((o) => (o as TaggedFabricObject).customKind === 'guide-line')
      .forEach((o) => canvas.remove(o));

    if (show && w > 0 && h > 0) {
      const strokeW = Math.max(1, Math.round(1.5 / Math.max(0.15, zoomRef.current)));
      const dash = [Math.max(4, Math.round(6 / Math.max(0.2, zoomRef.current))), Math.max(4, Math.round(6 / Math.max(0.2, zoomRef.current)))];

      const vLine = new Line([w / 2, 0, w / 2, h], {
        stroke: 'rgba(34, 211, 238, 0.45)',
        strokeWidth: strokeW,
        strokeDashArray: dash,
        selectable: false,
        evented: false,
        excludeFromExport: true,
        objectCaching: false,
      }) as TaggedFabricObject;
      vLine.customKind = 'guide-line';

      const hLine = new Line([0, h / 2, w, h / 2], {
        stroke: 'rgba(34, 211, 238, 0.45)',
        strokeWidth: strokeW,
        strokeDashArray: dash,
        selectable: false,
        evented: false,
        excludeFromExport: true,
        objectCaching: false,
      }) as TaggedFabricObject;
      hLine.customKind = 'guide-line';

      canvas.add(vLine, hLine);
    }
    canvas.renderAll();
  }, []);

  useEffect(() => {
    syncCenterGuideLines(imageSize.width, imageSize.height, showCenterGuides);
  }, [imageSize.width, imageSize.height, showCenterGuides, zoom, syncCenterGuideLines]);

  // Apply background image at FULL 1:1 native backstore resolution; scale ONLY CSS for crisp zooming
  const applyBackgroundToCanvas = useCallback(
    async (dataUrl: string, fitToViewport = false) => {
      const canvas = fabricRef.current;
      if (!canvas) return;

      const img = await FabricImage.fromURL(dataUrl);
      const imgW = img.width || 800;
      const imgH = img.height || 600;

      img.set({
        originX: 'left',
        originY: 'top',
        left: 0,
        top: 0,
        selectable: false,
        evented: false,
        objectCaching: false,
        imageSmoothing: true,
      });

      canvas.backgroundImage = img;
      setImageSize({ width: imgW, height: imgH });

      // Refresh native 1:1 offscreen pixel buffer for Canvas Loupe eyedropper
      try {
        const el = img.getElement();
        if (el) {
          const sampler = baseSamplerCanvasRef.current || document.createElement('canvas');
          sampler.width = imgW;
          sampler.height = imgH;
          const sCtx = sampler.getContext('2d', { willReadFrequently: true });
          if (sCtx) {
            sCtx.clearRect(0, 0, imgW, imgH);
            sCtx.drawImage(el, 0, 0, imgW, imgH);
            baseSamplerCanvasRef.current = sampler;
          }
        }
      } catch {
        // Non-fatal if canvas sampler fails
      }

      // Extract top quantized Photo colors (Canva style) in the background
      extractColors(dataUrl, {
        pixels: 24000,
        distance: 0.16,
        saturationDistance: 0.18,
        lightnessDistance: 0.14,
      })
        .then((extracted) => {
          if (extracted && extracted.length > 0) {
            setPhotoColors(extracted.slice(0, 6).map((c) => c.hex));
          }
        })
        .catch(() => {
          // Ignore quantization errors
        });

      if (canvas.width !== imgW || canvas.height !== imgH) {
        canvas.setDimensions({ width: imgW, height: imgH }, { backstoreOnly: true });
        canvas.setZoom(1);
      }

      let nextZoom = zoomRef.current;
      if (fitToViewport && canvasContainerRef.current) {
        const rect = canvasContainerRef.current.getBoundingClientRect();
        const padW = Math.max(240, rect.width - 56);
        const padH = Math.max(240, rect.height - 56);
        nextZoom = Math.min(1, padW / imgW, padH / imgH);
        nextZoom = Math.max(0.1, Math.round(nextZoom * 100) / 100);
        setZoom(nextZoom);
      }

      canvas.setDimensions(
        {
          width: `${Math.max(1, Math.round(imgW * nextZoom))}px`,
          height: `${Math.max(1, Math.round(imgH * nextZoom))}px`,
        },
        { cssOnly: true }
      );
      canvas.calcOffset();
      syncCenterGuideLines(imgW, imgH, showCenterGuidesRef.current);
      canvas.renderAll();
    },
    [syncCenterGuideLines]
  );

  const updateBaseImageWithHistory = useCallback(
    async (newDataUrl: string) => {
      if (baseDataUrlRef.current) {
        setBaseHistory((prev) => [...prev.slice(-14), baseDataUrlRef.current!]);
      }
      setBaseDataUrl(newDataUrl);
      await applyBackgroundToCanvas(newDataUrl, false);
    },
    [applyBackgroundToCanvas]
  );

  const handleUndoBackground = useCallback(async () => {
    if (baseHistory.length === 0) return;
    const prevUrl = baseHistory[baseHistory.length - 1];
    setBaseHistory((prev) => prev.slice(0, -1));
    setBaseDataUrl(prevUrl);
    await applyBackgroundToCanvas(prevUrl, false);
    setStatusMessage('Reverted last background change');
  }, [baseHistory, applyBackgroundToCanvas]);

  // Compare cropped ink glyph silhouette against Storia ONNX top-5 candidates via Pixel IoU,
  // strictly honoring physical stem-width weight so regular text never becomes super bold
  const matchBestFontByPixelIoU = async (
    block: OCRBlock
  ): Promise<{
    fontFamily: string;
    fontWeight: string;
    fontStyle: 'normal' | 'italic';
  }> => {
    const fallbackFamily = block.fontFamily || 'Inter';
    const fallbackWeight = block.fontWeight || '400';
    const fallbackStyle: 'normal' | 'italic' = block.fontStyle === 'italic' ? 'italic' : 'normal';
    const stemWeightNum = parseInt(String(fallbackWeight), 10) || 400;

    // Build focused candidate pool: neural top-5 from storia/font-classify-onnx + clean system twins
    const rawPool =
      block.fontCandidates && block.fontCandidates.length > 0
        ? block.fontCandidates
        : [
            { fontFamily: fallbackFamily, fontWeight: fallbackWeight, fontStyle: fallbackStyle, confidence: 1 },
            { fontFamily: 'Inter', fontWeight: fallbackWeight, fontStyle: fallbackStyle, confidence: 0.5 },
            { fontFamily: 'Montserrat', fontWeight: fallbackWeight, fontStyle: fallbackStyle, confidence: 0.45 },
            { fontFamily: 'Roboto', fontWeight: fallbackWeight, fontStyle: fallbackStyle, confidence: 0.4 },
            { fontFamily: 'Georgia', fontWeight: fallbackWeight, fontStyle: fallbackStyle, confidence: 0.35 },
          ];

    // Clamp each candidate's weight against detected physical stem thickness to prevent bold inflation
    const candidates = rawPool.map((c) => {
      let cw = parseInt(String(c.fontWeight || fallbackWeight), 10) || 400;
      if (stemWeightNum <= 400 && cw > 500) cw = 400;
      else if (stemWeightNum <= 500 && cw > 600) cw = 500;
      return {
        fontFamily: c.fontFamily,
        fontWeight: String(cw),
        fontStyle: (c.fontStyle === 'italic' ? 'italic' : fallbackStyle) as 'normal' | 'italic',
        confidence: c.confidence ?? 0.25,
      };
    });

    // Dynamically load Google Fonts stylesheets for all neural top candidates on demand
    await Promise.allSettled(
      candidates.map((c) =>
        ensureGoogleFontLoaded(c.fontFamily, c.fontWeight, c.fontStyle, block.text)
      )
    );

    if (!block.inkCropDataUrl || !block.text.trim()) {
      return {
        fontFamily: candidates[0].fontFamily,
        fontWeight: candidates[0].fontWeight,
        fontStyle: candidates[0].fontStyle,
      };
    }

    try {
      const cropImg = await new Promise<HTMLImageElement>((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = () => reject(new Error('Failed to decode ink crop'));
        img.src = block.inkCropDataUrl!;
      });

      const cw = cropImg.naturalWidth;
      const ch = cropImg.naturalHeight;
      if (cw < 4 || ch < 4) {
        return {
          fontFamily: candidates[0].fontFamily,
          fontWeight: candidates[0].fontWeight,
          fontStyle: candidates[0].fontStyle,
        };
      }

      const normH = 36;
      const normW = Math.min(220, Math.max(12, Math.round((cw / ch) * normH)));
      const targetAspect = cw / ch;

      const targetCanvas = document.createElement('canvas');
      targetCanvas.width = normW;
      targetCanvas.height = normH;
      const tCtx = targetCanvas.getContext('2d', { willReadFrequently: true });
      if (!tCtx) {
        return {
          fontFamily: candidates[0].fontFamily,
          fontWeight: candidates[0].fontWeight,
          fontStyle: candidates[0].fontStyle,
        };
      }

      tCtx.fillStyle = '#000000';
      tCtx.fillRect(0, 0, normW, normH);
      tCtx.drawImage(cropImg, 0, 0, normW, normH);
      const tData = tCtx.getImageData(0, 0, normW, normH).data;
      const totalPx = normW * normH;
      const targetMask = new Uint8Array(totalPx);
      let targetOn = 0;
      for (let i = 0; i < totalPx; i++) {
        if (tData[i * 4] >= 96) {
          targetMask[i] = 1;
          targetOn++;
        }
      }
      if (targetOn < 6) {
        return {
          fontFamily: candidates[0].fontFamily,
          fontWeight: candidates[0].fontWeight,
          fontStyle: candidates[0].fontStyle,
        };
      }

      const rw = Math.max(360, normW * 3);
      const rh = 76;
      const renderCanvas = document.createElement('canvas');
      renderCanvas.width = rw;
      renderCanvas.height = rh;
      const rCtx = renderCanvas.getContext('2d', { willReadFrequently: true });

      const normCanvas = document.createElement('canvas');
      normCanvas.width = normW;
      normCanvas.height = normH;
      const nCtx = normCanvas.getContext('2d', { willReadFrequently: true });

      if (!rCtx || !nCtx) {
        return {
          fontFamily: candidates[0].fontFamily,
          fontWeight: candidates[0].fontWeight,
          fontStyle: candidates[0].fontStyle,
        };
      }

      const scoreCandidate = (
        family: string,
        weight: string,
        style: 'normal' | 'italic',
        neuralConf: number
      ): number => {
        rCtx.clearRect(0, 0, rw, rh);
        rCtx.font = `${style} ${weight} 36px "${family}", sans-serif`;
        rCtx.fillStyle = '#ffffff';
        rCtx.textBaseline = 'alphabetic';
        rCtx.fillText(block.text, 10, 54);

        const rData = rCtx.getImageData(0, 0, rw, rh).data;
        let minX = rw;
        let minY = rh;
        let maxX = -1;
        let maxY = -1;
        for (let y = 0; y < rh; y++) {
          const rowOff = y * rw * 4;
          for (let x = 0; x < rw; x++) {
            if (rData[rowOff + x * 4 + 3] >= 80) {
              if (x < minX) minX = x;
              if (x > maxX) maxX = x;
              if (y < minY) minY = y;
              if (y > maxY) maxY = y;
            }
          }
        }
        if (maxX <= minX || maxY <= minY) return -1;

        const cropW = maxX - minX + 1;
        const cropH = maxY - minY + 1;

        nCtx.clearRect(0, 0, normW, normH);
        nCtx.drawImage(renderCanvas, minX, minY, cropW, cropH, 0, 0, normW, normH);
        const nData = nCtx.getImageData(0, 0, normW, normH).data;

        let inter = 0;
        let union = 0;
        for (let i = 0; i < totalPx; i++) {
          const tBit = targetMask[i];
          const cBit = nData[i * 4 + 3] >= 80 ? 1 : 0;
          if (tBit && cBit) inter++;
          if (tBit || cBit) union++;
        }
        if (union === 0) return -1;

        const iou = inter / union;
        const candAspect = cropW / cropH;
        const aspectDiff = Math.abs(candAspect - targetAspect) / Math.max(0.25, targetAspect);
        return iou * 0.65 + neuralConf * 0.45 - aspectDiff * 0.18;
      };

      let bestCand = candidates[0];
      let bestScore = -Infinity;

      for (const cand of candidates) {
        const sc = scoreCandidate(cand.fontFamily, cand.fontWeight, cand.fontStyle, cand.confidence);
        if (sc > bestScore) {
          bestScore = sc;
          bestCand = cand;
        }
      }

      return {
        fontFamily: bestCand.fontFamily,
        fontWeight: bestCand.fontWeight,
        fontStyle: bestCand.fontStyle,
      };
    } catch {
      return {
        fontFamily: candidates[0].fontFamily,
        fontWeight: candidates[0].fontWeight,
        fontStyle: candidates[0].fontStyle,
      };
    }
  };

  // Run OCR detection on current base image or user-drawn polygon ROI
  const runOCRDetection = useCallback(
    async (overrideUrl?: string, polygon?: [number, number][]) => {
      const targetUrl = overrideUrl || baseDataUrlRef.current;
      if (!targetUrl) return;

      const isRoi = Boolean(polygon && polygon.length >= 3);
      setIsLoading(true);
      setErrorBanner(null);
      setStatusMessage(
        isRoi
          ? 'Scanning selected text region at full resolution...'
          : 'Scanning text & coordinates at high resolution...'
      );
      try {
        const blob = await dataUrlToBlob(targetUrl);
        const res = await detectOCR(blob, polygon);
        if (!res.success) {
          setErrorBanner(res.error || 'OCR failed');
          setStatusMessage('OCR scan failed');
          return;
        }

        if (res.blocks.length > 0) {
          setCustomColors((prev) =>
            Array.from(new Set([...res.blocks.map((b) => b.color), ...prev])).slice(0, 12)
          );
        }

        const canvas = fabricRef.current;
        const strokeW = Math.max(1.5, Math.round(2 / Math.max(0.15, zoomRef.current)));

        if (isRoi) {
          if (res.blocks.length === 0) {
            setStatusMessage('No text found inside that loop — draw tighter around the words');
            return;
          }

          // Merge ROI blocks while removing duplicate boxes occupying the same spot
          setOcrBlocks((prev) => {
            const kept = prev.filter((oldB) => {
              const [ox, oy, ow, oh] = oldB.bbox;
              const ocx = ox + ow / 2;
              const ocy = oy + oh / 2;
              return !res.blocks.some((newB) => {
                const [nx, ny, nw, nh] = newB.bbox;
                return ocx >= nx && ocx <= nx + nw && ocy >= ny && ocy <= ny + nh;
              });
            });
            return [...res.blocks, ...kept];
          });

          if (canvas) {
            // Remove superseded overlapping ocr-box overlays on canvas
            const toRemove = canvas.getObjects().filter((o) => {
              const t = o as TaggedFabricObject;
              if (t.customKind !== 'ocr-box' || !t.ocrBlock) return false;
              const [ox, oy, ow, oh] = t.ocrBlock.bbox;
              const ocx = ox + ow / 2;
              const ocy = oy + oh / 2;
              return res.blocks.some((newB) => {
                const [nx, ny, nw, nh] = newB.bbox;
                return ocx >= nx && ocx <= nx + nw && ocy >= ny && ocy <= ny + nh;
              });
            });
            toRemove.forEach((o) => canvas.remove(o));

            let firstRect: TaggedFabricObject | null = null;
            res.blocks.forEach((block) => {
              const [bx, by, bw, bh] = block.bbox;
              const rect = new Rect({
                left: bx,
                top: by,
                width: Math.max(4, bw),
                height: Math.max(4, bh),
                originX: 'left',
                originY: 'top',
                fill: 'rgba(6, 182, 212, 0.14)',
                stroke: '#06b6d4',
                strokeWidth: strokeW,
                strokeUniform: true,
                rx: 2,
                ry: 2,
                hasControls: false,
                lockMovementX: true,
                lockMovementY: true,
                hoverCursor: 'pointer',
                objectCaching: false,
              }) as TaggedFabricObject;
              rect.customKind = 'ocr-box';
              rect.ocrBlock = block;
              canvas.add(rect);
              if (!firstRect) firstRect = rect;
            });
            if (firstRect) {
              canvas.setActiveObject(firstRect);
            }
            canvas.renderAll();
          }

          setSelectedOcrId(res.blocks[0].id);
          setStatusMessage(
            `Found ${res.blocks.length} text block${res.blocks.length === 1 ? '' : 's'} — click "Edit Text" to modify`
          );
          return;
        }

        setOcrBlocks(res.blocks);
        clearCanvasOverlays('ocr-box');

        if (canvas) {
          res.blocks.forEach((block) => {
            const [bx, by, bw, bh] = block.bbox;
            const rect = new Rect({
              left: bx,
              top: by,
              width: Math.max(4, bw),
              height: Math.max(4, bh),
              originX: 'left',
              originY: 'top',
              fill: 'rgba(6, 182, 212, 0.14)',
              stroke: '#06b6d4',
              strokeWidth: strokeW,
              strokeUniform: true,
              rx: 2,
              ry: 2,
              hasControls: false,
              lockMovementX: true,
              lockMovementY: true,
              hoverCursor: 'pointer',
              objectCaching: false,
            }) as TaggedFabricObject;
            rect.customKind = 'ocr-box';
            rect.ocrBlock = block;
            canvas.add(rect);
          });
          canvas.renderAll();
        }

        setStatusMessage(`Detected ${res.blocks.length} text block${res.blocks.length === 1 ? '' : 's'}`);
      } catch (err: any) {
        setErrorBanner(err?.message || 'Failed to connect to OCR backend');
        setStatusMessage('Backend error');
      } finally {
        setIsLoading(false);
      }
    },
    [clearCanvasOverlays]
  );

  // Measure rendered Fabric alpha pixels and lock an IText onto exact original [bx, by, bw, bh]
  const fitITextToBlockBox = useCallback(
    (
      textObj: IText,
      bbox: [number, number, number, number],
      inkHeight: number,
      isCenteredOnCard: boolean,
      angle: number
    ) => {
      const [bx, by, bw, bh] = bbox;
      const targetInkH = Math.max(8, inkHeight || bh);
      const textStr = textObj.text || '';
      let initialSize = Math.max(8, textObj.fontSize || 16);

      // Quick Canvas 2D starting height estimate before offscreen Fabric measurement
      const measureCanvas = document.createElement('canvas');
      const mCtx = measureCanvas.getContext('2d');
      if (mCtx && textStr) {
        const fam = textObj.fontFamily || 'Inter';
        const wt = String(textObj.fontWeight || '400');
        const st = textObj.fontStyle === 'italic' ? 'italic' : 'normal';
        for (let i = 0; i < 3; i++) {
          mCtx.font = `${st} ${wt} ${initialSize}px "${fam}", sans-serif`;
          const metrics = mCtx.measureText(textStr);
          const renderedInkH =
            (metrics.actualBoundingBoxAscent || 0) + (metrics.actualBoundingBoxDescent || 0);
          if (renderedInkH > 2) {
            initialSize = Math.max(8, initialSize * (targetInkH / renderedInkH));
          }
        }
      }

      const boxCenterX = bx + bw / 2;
      const boxCenterY = by + bh / 2;

      textObj.set({
        left: isCenteredOnCard ? boxCenterX : bx,
        top: boxCenterY,
        originX: isCenteredOnCard ? 'center' : 'left',
        originY: 'center',
        textAlign: isCenteredOnCard ? 'center' : 'left',
        fontSize: initialSize,
        charSpacing: 0,
        scaleX: 1,
        scaleY: 1,
        angle: angle || 0,
      });

      const measureFabricInkBox = (obj: IText) => {
        try {
          obj.initDimensions();
          const el = obj.toCanvasElement({ enableRetinaScaling: false, withoutTransform: true });
          const ctx = el.getContext('2d', { willReadFrequently: true });
          if (!ctx || el.width < 2 || el.height < 2) return null;
          const data = ctx.getImageData(0, 0, el.width, el.height).data;
          let minX = el.width;
          let minY = el.height;
          let maxX = -1;
          let maxY = -1;
          for (let y = 0; y < el.height; y++) {
            const rowOff = y * el.width * 4;
            for (let x = 0; x < el.width; x++) {
              if (data[rowOff + x * 4 + 3] >= 28) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            }
          }
          if (maxX <= minX || maxY <= minY) return null;
          return {
            minX,
            inkW: maxX - minX + 1,
            inkH: maxY - minY + 1,
            centerOffsetX: (minX + maxX) / 2 - el.width / 2,
            centerOffsetY: (minY + maxY) / 2 - el.height / 2,
          };
        } catch {
          return null;
        }
      };

      // Pass 1: Closed-loop fontSize height lock directly on Fabric's rendered pixels
      for (let pass = 0; pass < 2; pass++) {
        const m = measureFabricInkBox(textObj);
        if (!m || m.inkH < 3) break;
        if (Math.abs(m.inkH - targetInkH) <= 0.4) break;
        const nextSize = Math.max(8, (textObj.fontSize || initialSize) * (targetInkH / m.inkH));
        textObj.set('fontSize', nextSize);
      }
      textObj.set('fontSize', Math.round((textObj.fontSize || initialSize) * 10) / 10);

      // Pass 2: Match horizontal span cleanly via charSpacing first, then subtle scaleX if still > 2.5% off
      const mAfterH = measureFabricInkBox(textObj);
      if (mAfterH && bw > 6 && textStr.length > 1) {
        const deltaW = bw - mAfterH.inkW;
        if (Math.abs(deltaW) > 1.5) {
          const curSize = Math.max(8, textObj.fontSize || 16);
          const extraPxPerGap = deltaW / (textStr.length - 1);
          const spacing = Math.min(220, Math.max(-35, Math.round((extraPxPerGap / curSize) * 1000)));
          if (spacing !== 0) {
            textObj.set('charSpacing', spacing);
          }
        }
      }

      const mAfterSpacing = measureFabricInkBox(textObj);
      if (mAfterSpacing && mAfterSpacing.inkW > 4 && bw > 6) {
        if (Math.abs(bw - mAfterSpacing.inkW) / bw > 0.025) {
          const ratioX = Math.max(0.78, Math.min(1.28, bw / mAfterSpacing.inkW));
          textObj.set('scaleX', Math.round(ratioX * 1000) / 1000);
        }
      }

      // Pass 3: Snap rendered ink origin directly onto [bx, by, bw, bh]
      const finalMetrics = measureFabricInkBox(textObj);
      if (finalMetrics) {
        const sx = textObj.scaleX || 1;
        const sy = textObj.scaleY || 1;
        textObj.set({
          left: isCenteredOnCard
            ? boxCenterX - finalMetrics.centerOffsetX * sx
            : bx - finalMetrics.minX * sx,
          top: boxCenterY - finalMetrics.centerOffsetY * sy,
        });
      }

      textObj.setCoords();
    },
    []
  );

  // Calibrate font twin, weight, slant, size, spacing & exact pixel location via closed-loop Fabric render fit
  const createMatchedIText = useCallback(
    async (
      block: OCRBlock,
      imgW: number,
      originalPatch?: { dataUrl: string | null; rect: [number, number, number, number] }
    ) => {
      const matched = await matchBestFontByPixelIoU(block);
      const chosenFont = matched.fontFamily;
      const chosenWeight = matched.fontWeight;
      const chosenStyle = matched.fontStyle;

      await ensureGoogleFontLoaded(chosenFont, chosenWeight, chosenStyle, block.text);

      const [bx, by, bw, bh] = block.bbox;
      const targetInkH = Math.max(8, block.inkHeight || bh);
      const boxCenterX = bx + bw / 2;
      const isCenteredOnCard = imgW > 0 && Math.abs(boxCenterX - imgW / 2) <= imgW * 0.085;

      const textObj = new IText(block.text, {
        left: bx,
        top: by,
        fontFamily: chosenFont,
        fontSize: Math.max(10, block.fontSize),
        fill: block.color,
        fontWeight: chosenWeight,
        fontStyle: chosenStyle,
        underline: Boolean(block.underline),
        angle: block.angle || 0,
        objectCaching: false,
      }) as TaggedFabricObject & IText;
      textObj.customKind = 'user-text';

      fitITextToBlockBox(textObj, block.bbox, targetInkH, isCenteredOnCard, block.angle || 0);

      const fontCandidates =
        block.fontCandidates && block.fontCandidates.length > 0
          ? block.fontCandidates
          : [{ fontFamily: chosenFont, fontWeight: chosenWeight, fontStyle: chosenStyle, confidence: 1 }];
      const colorCandidates =
        block.colorCandidates && block.colorCandidates.length > 0
          ? block.colorCandidates
          : [block.color];

      textObj.ocrMeta = {
        bbox: block.bbox,
        inkHeight: targetInkH,
        isCenteredOnCard,
        angle: block.angle || 0,
        aiPick: { fontFamily: chosenFont, fontWeight: chosenWeight, fontStyle: chosenStyle },
        fontCandidates,
        colorCandidates,
        originalPatchDataUrl: originalPatch?.dataUrl || null,
        originalPatchRect: originalPatch?.rect || block.bbox,
      };

      return textObj;
    },
    [fitITextToBlockBox]
  );

  // Run barcode/QR scanner on current base image
  const runBarcodeScanner = useCallback(async () => {
    const targetUrl = baseDataUrlRef.current;
    if (!targetUrl) return;

    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage('Scanning for barcodes & QR codes...');
    try {
      const blob = await dataUrlToBlob(targetUrl);
      const res = await scanBarcode(blob);
      if (!res.success) {
        setErrorBanner(res.error || 'Barcode scan failed');
        return;
      }
      setScannedCodes(res.codes.map((c) => ({ type: c.type, data: c.data })));
      if (res.found_count > 0) {
        setStatusMessage(`Found ${res.found_count} scannable code(s)`);
      } else {
        setStatusMessage('No readable barcode detected on base image');
      }
    } catch (err: any) {
      setErrorBanner(err?.message || 'Barcode scan error');
    } finally {
      setIsLoading(false);
    }
  }, []);

  // Show green dashed bbox preview after segmentation
  const showSegmentedBoundingBox = useCallback(
    (res: SegmentResponse) => {
      const canvas = fabricRef.current;
      if (!canvas) return;
      clearCanvasOverlays('sam-box');
      const [bx, by, bw, bh] = res.bbox;
      const strokeW = Math.max(2, Math.round(3 / Math.max(0.15, zoomRef.current)));
      const rect = new Rect({
        left: bx,
        top: by,
        width: bw,
        height: bh,
        originX: 'left',
        originY: 'top',
        fill: 'rgba(16, 185, 129, 0.16)',
        stroke: '#10b981',
        strokeWidth: strokeW,
        strokeDashArray: [8, 5],
        strokeUniform: true,
        selectable: false,
        evented: false,
        objectCaching: false,
      }) as TaggedFabricObject;
      rect.customKind = 'sam-box';
      canvas.add(rect);
      canvas.renderAll();
    },
    [clearCanvasOverlays]
  );

  // Perform Samsung Gallery-style Smart Lasso segmentation from freehand polygon
  const runLassoSegmentation = useCallback(
    async (polygon: [number, number][]) => {
      const targetUrl = baseDataUrlRef.current;
      if (!targetUrl) return;

      setIsLoading(true);
      setErrorBanner(null);
      setStatusMessage('Snapping to object boundary...');
      try {
        const blob = await dataUrlToBlob(targetUrl);
        const res = await segmentLasso(blob, polygon, samModeRef.current);
        if (!res.success) {
          setErrorBanner(res.error || 'Lasso segmentation failed');
          return;
        }
        setSegmentedObject(res);
        showSegmentedBoundingBox(res);
        setStatusMessage('Object isolated — Erase, Detach, or Replace Photo');
      } catch (err: any) {
        setErrorBanner(err?.message || 'Lasso segmentation request failed');
      } finally {
        setIsLoading(false);
      }
    },
    [showSegmentedBoundingBox]
  );

  // Perform fast point segmentation if user clicks instead of dragging a loop
  const runPointSegmentation = useCallback(
    async (x: number, y: number) => {
      const targetUrl = baseDataUrlRef.current;
      if (!targetUrl) return;

      setIsLoading(true);
      setErrorBanner(null);
      setStatusMessage('Isolating clicked object...');
      try {
        const blob = await dataUrlToBlob(targetUrl);
        const pointMode = samModeRef.current === 'ai' ? 'ai' : 'fast';
        const res = await segmentClick(blob, x, y, 160, pointMode);
        if (!res.success) {
          setErrorBanner(res.error || 'Segmentation failed');
          return;
        }
        setSegmentedObject(res);
        showSegmentedBoundingBox(res);
        setStatusMessage('Object isolated — Erase, Detach, or Replace Photo');
      } catch (err: any) {
        setErrorBanner(err?.message || 'Segmentation request failed');
      } finally {
        setIsLoading(false);
      }
    },
    [showSegmentedBoundingBox]
  );

  // Manual rectangle eraser uses full box erasure (`mode: 'box'`) with texture synthesis
  const runManualRegionInpaint = useCallback(
    async (bbox: [number, number, number, number]) => {
      const targetUrl = baseDataUrlRef.current;
      if (!targetUrl) return;

      setIsLoading(true);
      setErrorBanner(null);
      setStatusMessage('Inpainting selected area with texture synthesis...');
      try {
        const blob = await dataUrlToBlob(targetUrl);
        const res = await inpaintErase(blob, [{ bbox, mode: 'box' }], 2);
        if (!res.success) {
          setErrorBanner(res.error || 'Inpainting failed');
          return;
        }
        await updateBaseImageWithHistory(res.image_data_url);
        setStatusMessage('Area erased cleanly');
      } catch (err: any) {
        setErrorBanner(err?.message || 'Inpainting error');
      } finally {
        setIsLoading(false);
      }
    },
    [updateBaseImageWithHistory]
  );

  // Initialize Fabric canvas once
  useEffect(() => {
    if (!canvasElRef.current || fabricRef.current) return;

    const canvas = new Canvas(canvasElRef.current, {
      preserveObjectStacking: true,
      selection: true,
      enableRetinaScaling: false,
      imageSmoothingEnabled: true,
      fireRightClick: true,
      stopContextMenu: true,
    });
    fabricRef.current = canvas;

    canvas.on('selection:created', (e) => syncSelectedObjectProps(e.selected?.[0] || null));
    canvas.on('selection:updated', (e) => syncSelectedObjectProps(e.selected?.[0] || null));
    canvas.on('selection:cleared', () => {
      setActiveTextProps(null);
      setHasSelectedLayer(false);
      setSelectedOcrId(null);
    });
    canvas.on('object:modified', (e) => {
      clearCanvasOverlays('snap-guide');
      syncSelectedObjectProps(e.target);
    });

    // Magnetic Center Axis Snap & Dynamic Aim Guides while dragging any layer
    canvas.on('object:moving', (e) => {
      const obj = e.target;
      const { width: w, height: h } = imageSizeRef.current;
      if (!obj || !w || !h) return;

      const t = obj as TaggedFabricObject;
      if (t.customKind === 'ocr-box') return;

      clearCanvasOverlays('snap-guide');

      const snapDist = Math.max(8, Math.round(12 / Math.max(0.2, zoomRef.current)));
      const center = obj.getCenterPoint();
      let snappedX = center.x;
      let snappedY = center.y;
      let hitX = false;
      let hitY = false;

      if (Math.abs(center.x - w / 2) <= snapDist) {
        snappedX = w / 2;
        hitX = true;
      }
      if (Math.abs(center.y - h / 2) <= snapDist) {
        snappedY = h / 2;
        hitY = true;
      }

      if (hitX || hitY) {
        obj.setPositionByOrigin(new Point(snappedX, snappedY), 'center', 'center');
        const strokeW = Math.max(1.5, Math.round(2 / Math.max(0.2, zoomRef.current)));

        if (hitX) {
          const lineX = new Line([w / 2, 0, w / 2, h], {
            stroke: '#22d3ee',
            strokeWidth: strokeW,
            selectable: false,
            evented: false,
            excludeFromExport: true,
            objectCaching: false,
          }) as TaggedFabricObject;
          lineX.customKind = 'snap-guide';
          canvas.add(lineX);
        }

        if (hitY) {
          const lineY = new Line([0, h / 2, w, h / 2], {
            stroke: '#22d3ee',
            strokeWidth: strokeW,
            selectable: false,
            evented: false,
            excludeFromExport: true,
            objectCaching: false,
          }) as TaggedFabricObject;
          lineY.customKind = 'snap-guide';
          canvas.add(lineY);
        }
      }
    });

    let isDrawingErase = false;
    let eraseStart = { x: 0, y: 0 };
    let draftRect: TaggedFabricObject | null = null;

    let isDrawingLasso = false;
    let lassoMode: 'sam' | 'ocr' = 'sam';
    let lassoPoints: [number, number][] = [];
    let draftLasso: TaggedFabricObject | null = null;

    canvas.on('mouse:down', (opt) => {
      const mouseEv = opt.e as MouseEvent;
      // Ignore right/middle clicks or Space-panning inside Fabric handlers
      if (mouseEv?.button === 2 || mouseEv?.button === 1 || isPanningRef.current || isSpaceHeldRef.current) {
        return;
      }

      const tool = activeToolRef.current;
      const target = opt.target as TaggedFabricObject | undefined;

      if (tool === 'inpaint' && target?.customKind === 'ocr-box' && target.ocrBlock) {
        const block = target.ocrBlock;
        void (async () => {
          if (!baseDataUrlRef.current) return;
          setIsLoading(true);
          setStatusMessage(`Erasing "${block.text}"...`);
          try {
            const blob = await dataUrlToBlob(baseDataUrlRef.current);
            const res = await inpaintErase(blob, [{ polygon: block.polygon }], 2);
            if (res.success) {
              await updateBaseImageWithHistory(res.image_data_url);
              canvas.remove(target);
              setOcrBlocks((prev) => prev.filter((b) => b.id !== block.id));
              setStatusMessage('Text erased cleanly');
            }
          } catch (err: any) {
            setErrorBanner(err?.message || 'Erase failed');
          } finally {
            setIsLoading(false);
          }
        })();
        return;
      }

      if (!opt.scenePoint || !baseDataUrlRef.current) return;

      if (
        (tool === 'sam' && (!target || target.customKind === 'sam-box' || target.customKind === 'guide-line')) ||
        (tool === 'ocr' && (!target || target.customKind === 'guide-line' || target.customKind === 'sam-box'))
      ) {
        isDrawingLasso = true;
        lassoMode = tool === 'ocr' ? 'ocr' : 'sam';
        lassoPoints = [[opt.scenePoint.x, opt.scenePoint.y]];
        clearCanvasOverlays('lasso-draft');
        const strokeW = Math.max(2, Math.round(3 / Math.max(0.15, zoomRef.current)));
        const isOcr = lassoMode === 'ocr';
        const poly = new Polyline(
          lassoPoints.map(([x, y]) => ({ x, y })),
          {
            stroke: isOcr ? '#06b6d4' : '#10b981',
            strokeWidth: strokeW,
            strokeUniform: true,
            fill: isOcr ? 'rgba(6, 182, 212, 0.14)' : 'rgba(16, 185, 129, 0.14)',
            selectable: false,
            evented: false,
            objectCaching: false,
          }
        ) as TaggedFabricObject;
        poly.customKind = 'lasso-draft';
        draftLasso = poly;
        canvas.add(poly);
        canvas.renderAll();
        return;
      }

      if (tool === 'inpaint' && (!target || target.customKind === 'guide-line')) {
        isDrawingErase = true;
        eraseStart = { x: opt.scenePoint.x, y: opt.scenePoint.y };
        const strokeW = Math.max(2, Math.round(2.5 / Math.max(0.15, zoomRef.current)));
        const rect = new Rect({
          left: eraseStart.x,
          top: eraseStart.y,
          width: 1,
          height: 1,
          originX: 'left',
          originY: 'top',
          fill: 'rgba(244, 63, 94, 0.25)',
          stroke: '#f43f5e',
          strokeWidth: strokeW,
          strokeUniform: true,
          selectable: false,
          evented: false,
          objectCaching: false,
        }) as TaggedFabricObject;
        rect.customKind = 'erase-draft';
        draftRect = rect;
        canvas.add(rect);
      }
    });

    canvas.on('mouse:move', (opt) => {
      if (isPanningRef.current || isSpaceHeldRef.current) return;
      if (!opt.scenePoint) return;

      if (isDrawingLasso) {
        const last = lassoPoints[lassoPoints.length - 1];
        const dx = opt.scenePoint.x - last[0];
        const dy = opt.scenePoint.y - last[1];
        if (Math.hypot(dx, dy) >= Math.max(3, 5 / Math.max(0.15, zoomRef.current))) {
          lassoPoints.push([opt.scenePoint.x, opt.scenePoint.y]);
          if (draftLasso) canvas.remove(draftLasso);
          const strokeW = Math.max(2, Math.round(3 / Math.max(0.15, zoomRef.current)));
          const isOcr = lassoMode === 'ocr';
          const poly = new Polyline(
            lassoPoints.map(([x, y]) => ({ x, y })),
            {
              stroke: isOcr ? '#06b6d4' : '#10b981',
              strokeWidth: strokeW,
              strokeUniform: true,
              fill: isOcr ? 'rgba(6, 182, 212, 0.14)' : 'rgba(16, 185, 129, 0.14)',
              selectable: false,
              evented: false,
              objectCaching: false,
            }
          ) as TaggedFabricObject;
          poly.customKind = 'lasso-draft';
          draftLasso = poly;
          canvas.add(poly);
          canvas.renderAll();
        }
        return;
      }

      if (isDrawingErase && draftRect) {
        const curX = opt.scenePoint.x;
        const curY = opt.scenePoint.y;
        const left = Math.min(eraseStart.x, curX);
        const top = Math.min(eraseStart.y, curY);
        const width = Math.abs(curX - eraseStart.x);
        const height = Math.abs(curY - eraseStart.y);
        draftRect.set({ left, top, width, height });
        canvas.renderAll();
      }
    });

    canvas.on('mouse:up', () => {
      clearCanvasOverlays('snap-guide');

      if (isDrawingLasso) {
        isDrawingLasso = false;
        const finishedMode = lassoMode;
        if (draftLasso) {
          canvas.remove(draftLasso);
          draftLasso = null;
        }
        canvas.renderAll();

        if (lassoPoints.length > 0) {
          const xs = lassoPoints.map((p) => p[0]);
          const ys = lassoPoints.map((p) => p[1]);
          const minX = Math.min(...xs);
          const maxX = Math.max(...xs);
          const minY = Math.min(...ys);
          const maxY = Math.max(...ys);
          const spanX = maxX - minX;
          const spanY = maxY - minY;

          if (finishedMode === 'ocr') {
            if (Math.max(spanX, spanY) >= 12) {
              // Ensure even a nearly-horizontal underline stroke gets vertical margin around text
              let roiPoly = lassoPoints;
              if (lassoPoints.length < 4 || spanX < 14 || spanY < 14) {
                const padY = spanY < 14 ? 18 : 0;
                const padX = spanX < 14 ? 18 : 0;
                roiPoly = [
                  [minX - padX, minY - padY],
                  [maxX + padX, minY - padY],
                  [maxX + padX, maxY + padY],
                  [minX - padX, maxY + padY],
                ];
              }
              void runOCRDetection(undefined, roiPoly);
            } else {
              setStatusMessage('Draw a loop around the specific text area you want to edit');
            }
          } else if (lassoPoints.length >= 5 && Math.max(spanX, spanY) >= 12) {
            void runLassoSegmentation(lassoPoints);
          } else {
            const [cx, cy] = lassoPoints[0];
            void runPointSegmentation(cx, cy);
          }
        }
        lassoPoints = [];
        return;
      }

      if (isDrawingErase && draftRect) {
        isDrawingErase = false;
        const bx = Math.round(draftRect.left || 0);
        const by = Math.round(draftRect.top || 0);
        const bw = Math.round(draftRect.width || 0);
        const bh = Math.round(draftRect.height || 0);
        canvas.remove(draftRect);
        draftRect = null;
        canvas.renderAll();

        if (bw >= 6 && bh >= 6) {
          void runManualRegionInpaint([bx, by, bw, bh]);
        }
      }
    });

    return () => {
      canvas.dispose();
      fabricRef.current = null;
    };
  }, [
    clearCanvasOverlays,
    runLassoSegmentation,
    runManualRegionInpaint,
    runOCRDetection,
    runPointSegmentation,
    syncSelectedObjectProps,
    updateBaseImageWithHistory,
  ]);

  // Global Right-Click Drag / Space+Drag / Keyboard Panning & Arrow Nudge controls
  useEffect(() => {
    const handleMouseMove = (e: MouseEvent) => {
      if (!isPanningRef.current || !canvasContainerRef.current) return;
      const dx = e.clientX - panOriginRef.current.x;
      const dy = e.clientY - panOriginRef.current.y;
      canvasContainerRef.current.scrollLeft = panOriginRef.current.scrollLeft - dx;
      canvasContainerRef.current.scrollTop = panOriginRef.current.scrollTop - dy;
    };

    const handleMouseUp = () => {
      if (isPanningRef.current) {
        isPanningRef.current = false;
        setIsPanningUI(false);
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const tag = target?.tagName?.toLowerCase();
      if (tag === 'input' || tag === 'textarea' || tag === 'select' || target?.isContentEditable) {
        return;
      }

      const canvas = fabricRef.current;
      const activeObj = canvas?.getActiveObject();
      if (activeObj instanceof IText && activeObj.isEditing) {
        return;
      }

      if (e.code === 'Space') {
        isSpaceHeldRef.current = true;
        if (baseDataUrlRef.current) e.preventDefault();
        return;
      }

      const step = e.shiftKey ? 140 : 55;
      const nudge = e.shiftKey ? 10 : 1;
      const container = canvasContainerRef.current;

      // W/A/S/D always pan viewport; Arrow keys pan when no layer is selected (or when Space/Alt held)
      const isPanKey =
        e.key === 'w' ||
        e.key === 'W' ||
        e.key === 'a' ||
        e.key === 'A' ||
        e.key === 's' ||
        e.key === 'S' ||
        e.key === 'd' ||
        e.key === 'D' ||
        ((!activeObj || isSpaceHeldRef.current || e.altKey) &&
          (e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === 'ArrowLeft' || e.key === 'ArrowRight'));

      if (isPanKey && container) {
        e.preventDefault();
        if (e.key === 'ArrowUp' || e.key === 'w' || e.key === 'W') container.scrollTop -= step;
        if (e.key === 'ArrowDown' || e.key === 's' || e.key === 'S') container.scrollTop += step;
        if (e.key === 'ArrowLeft' || e.key === 'a' || e.key === 'A') container.scrollLeft -= step;
        if (e.key === 'ArrowRight' || e.key === 'd' || e.key === 'D') container.scrollLeft += step;
        return;
      }

      // If an editable layer is selected, Arrow keys nudge it pixel-precisely
      if (activeObj && canvas && (e.key === 'ArrowUp' || e.key === 'ArrowDown' || e.key === 'ArrowLeft' || e.key === 'ArrowRight')) {
        e.preventDefault();
        if (e.key === 'ArrowUp') activeObj.set('top', (activeObj.top || 0) - nudge);
        if (e.key === 'ArrowDown') activeObj.set('top', (activeObj.top || 0) + nudge);
        if (e.key === 'ArrowLeft') activeObj.set('left', (activeObj.left || 0) - nudge);
        if (e.key === 'ArrowRight') activeObj.set('left', (activeObj.left || 0) + nudge);
        activeObj.setCoords();
        canvas.renderAll();
        syncSelectedObjectProps(activeObj);
      }
    };

    const handleKeyUp = (e: KeyboardEvent) => {
      if (e.code === 'Space') {
        isSpaceHeldRef.current = false;
      }
    };

    window.addEventListener('mousemove', handleMouseMove);
    window.addEventListener('mouseup', handleMouseUp);
    window.addEventListener('keydown', handleKeyDown);
    window.addEventListener('keyup', handleKeyUp);
    return () => {
      window.removeEventListener('mousemove', handleMouseMove);
      window.removeEventListener('mouseup', handleMouseUp);
      window.removeEventListener('keydown', handleKeyDown);
      window.removeEventListener('keyup', handleKeyUp);
    };
  }, [syncSelectedObjectProps]);

  // Update Fabric canvas cursor & selectability when activeTool changes
  useEffect(() => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const isInteractiveSelect = activeTool === 'select' || activeTool === 'ocr';
    canvas.selection = activeTool === 'select';
    canvas.defaultCursor =
      activeTool === 'sam' || activeTool === 'inpaint' || activeTool === 'ocr' ? 'crosshair' : 'default';

    canvas.forEachObject((obj) => {
      const t = obj as TaggedFabricObject;
      if (
        t.customKind === 'sam-box' ||
        t.customKind === 'erase-draft' ||
        t.customKind === 'lasso-draft' ||
        t.customKind === 'guide-line' ||
        t.customKind === 'snap-guide'
      ) {
        obj.selectable = false;
        obj.evented = false;
      } else if (t.customKind === 'ocr-box') {
        obj.selectable = isInteractiveSelect;
        obj.evented = isInteractiveSelect || activeTool === 'inpaint';
      } else {
        obj.selectable = isInteractiveSelect;
        obj.evented = isInteractiveSelect;
      }
    });
    canvas.renderAll();
  }, [activeTool]);

  // Zoom strictly updates CSS display dimensions so native full-res backstore never clears or blurs
  useEffect(() => {
    const canvas = fabricRef.current;
    if (!canvas || !imageSize.width || !imageSize.height) return;
    canvas.setDimensions(
      {
        width: `${Math.max(1, Math.round(imageSize.width * zoom))}px`,
        height: `${Math.max(1, Math.round(imageSize.height * zoom))}px`,
      },
      { cssOnly: true }
    );
    canvas.calcOffset();
    canvas.renderAll();
  }, [zoom, imageSize]);

  // Start panning when holding Right Mouse Button, Middle Mouse Button, or Space + Left Mouse
  const handleContainerMouseDownCapture = (e: React.MouseEvent<HTMLDivElement>) => {
    if (!baseDataUrl || !canvasContainerRef.current) return;
    if (e.button === 2 || e.button === 1 || (e.button === 0 && isSpaceHeldRef.current)) {
      e.preventDefault();
      e.stopPropagation();
      isPanningRef.current = true;
      setIsPanningUI(true);
      panOriginRef.current = {
        x: e.clientX,
        y: e.clientY,
        scrollLeft: canvasContainerRef.current.scrollLeft,
        scrollTop: canvasContainerRef.current.scrollTop,
      };
    }
  };

  // Handle uploading main document/card image
  const handleUploadImage = async (file: File) => {
    setErrorBanner(null);
    const reader = new FileReader();
    reader.onload = async (ev) => {
      const dataUrl = ev.target?.result as string;
      if (!dataUrl) return;

      const canvas = fabricRef.current;
      if (canvas) {
        canvas.getObjects().forEach((o) => canvas.remove(o));
      }
      setOcrBlocks([]);
      setSelectedOcrId(null);
      setSegmentedObject(null);
      setScannedCodes([]);
      setBaseHistory([]);
      setActiveTextProps(null);
      setActiveTextMeta(null);
      setPhotoColors([]);
      setCustomColors([]);
      setIsColorPanelOpen(false);
      setIsLoupeActive(false);
      setIsPeekingOriginal(false);
      committedStyleSnapshotRef.current = null;

      setBaseDataUrl(dataUrl);
      await applyBackgroundToCanvas(dataUrl, true);
      setActiveTool('ocr');
      setStatusMessage('Image loaded — draw a loop around the text you want to edit');
    };
    reader.readAsDataURL(file);
  };

  // Handle tool switching from sidebar
  const handleSelectTool = async (tool: ActiveTool) => {
    setActiveTool(tool);
    if (tool === 'ocr') {
      if (baseDataUrl) {
        setStatusMessage('Draw a loop around the specific text area you want to edit');
      }
    } else if (tool === 'scan' && baseDataUrl) {
      await runBarcodeScanner();
    } else if (tool !== 'sam') {
      clearCanvasOverlays('sam-box');
      setSegmentedObject(null);
    }
  };

  const captureOriginalPatch = (
    bbox: [number, number, number, number]
  ): { dataUrl: string | null; rect: [number, number, number, number] } => {
    const sampler = baseSamplerCanvasRef.current;
    if (!sampler) return { dataUrl: null, rect: bbox };
    const pad = 6;
    const [bx, by, bw, bh] = bbox;
    const px = Math.max(0, Math.floor(bx - pad));
    const py = Math.max(0, Math.floor(by - pad));
    const pw = Math.min(sampler.width - px, Math.ceil(bw + pad * 2));
    const ph = Math.min(sampler.height - py, Math.ceil(bh + pad * 2));
    if (pw < 4 || ph < 4) return { dataUrl: null, rect: bbox };
    try {
      const c = document.createElement('canvas');
      c.width = pw;
      c.height = ph;
      const ctx = c.getContext('2d');
      if (!ctx) return { dataUrl: null, rect: bbox };
      ctx.drawImage(sampler, px, py, pw, ph, 0, 0, pw, ph);
      return { dataUrl: c.toDataURL('image/png'), rect: [px, py, pw, ph] };
    } catch {
      return { dataUrl: null, rect: bbox };
    }
  };

  // Convert one OCR block into a centered/left-aligned matched editable IText layer
  const handleEditOcrBlock = async (block: OCRBlock) => {
    if (!baseDataUrl || !fabricRef.current) return;

    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage(`Preparing "${block.text}" for editing...`);
    try {
      const originalPatch = captureOriginalPatch(block.bbox);
      const blob = await dataUrlToBlob(baseDataUrl);
      // Ink-only stroke erasure (dilation=2) leaves background texture untouched around letters
      const res = await inpaintErase(blob, [{ polygon: block.polygon }], 2);
      if (!res.success) {
        setErrorBanner(res.error || 'Failed to erase original text');
        return;
      }

      await updateBaseImageWithHistory(res.image_data_url);

      const canvas = fabricRef.current;
      const matchOverlay = canvas.getObjects().find(
        (o) => (o as TaggedFabricObject).customKind === 'ocr-box' && (o as TaggedFabricObject).ocrBlock?.id === block.id
      );
      if (matchOverlay) canvas.remove(matchOverlay);

      setOcrBlocks((prev) => prev.filter((b) => b.id !== block.id));
      setSelectedOcrId(null);

      const textObj = await createMatchedIText(block, imageSize.width, originalPatch);
      canvas.add(textObj);
      canvas.setActiveObject(textObj);
      setActiveTool('select');
      syncSelectedObjectProps(textObj);
      canvas.renderAll();
      setStatusMessage('Hover or click any font/color variation on the right to compare');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Error converting text');
    } finally {
      setIsLoading(false);
    }
  };

  // Erase one OCR block permanently using ink-only stroke extraction
  const handleEraseOcrBlock = async (block: OCRBlock) => {
    if (!baseDataUrl || !fabricRef.current) return;

    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage(`Erasing "${block.text}"...`);
    try {
      const blob = await dataUrlToBlob(baseDataUrl);
      const res = await inpaintErase(blob, [{ polygon: block.polygon }], 2);
      if (!res.success) {
        setErrorBanner(res.error || 'Failed to erase text');
        return;
      }

      await updateBaseImageWithHistory(res.image_data_url);

      const canvas = fabricRef.current;
      const matchOverlay = canvas.getObjects().find(
        (o) => (o as TaggedFabricObject).customKind === 'ocr-box' && (o as TaggedFabricObject).ocrBlock?.id === block.id
      );
      if (matchOverlay) canvas.remove(matchOverlay);

      setOcrBlocks((prev) => prev.filter((b) => b.id !== block.id));
      setSelectedOcrId(null);
      setStatusMessage('Text erased cleanly');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Erase failed');
    } finally {
      setIsLoading(false);
    }
  };

  // Batch convert ALL detected OCR blocks at once
  const handleConvertAllOcrBlocks = async () => {
    if (!baseDataUrl || !fabricRef.current || ocrBlocks.length === 0) return;

    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage(`Converting ${ocrBlocks.length} text regions to editable layers...`);
    try {
      const patches = ocrBlocks.map((b) => captureOriginalPatch(b.bbox));
      const blob = await dataUrlToBlob(baseDataUrl);
      const regions = ocrBlocks.map((b) => ({ polygon: b.polygon }));
      const res = await inpaintErase(blob, regions, 2);
      if (!res.success) {
        setErrorBanner(res.error || 'Batch inpainting failed');
        return;
      }

      await updateBaseImageWithHistory(res.image_data_url);
      clearCanvasOverlays('ocr-box');

      const canvas = fabricRef.current;
      for (let i = 0; i < ocrBlocks.length; i++) {
        const textObj = await createMatchedIText(ocrBlocks[i], imageSize.width, patches[i]);
        canvas.add(textObj);
      }

      setOcrBlocks([]);
      setSelectedOcrId(null);
      setActiveTool('select');
      canvas.renderAll();
      setStatusMessage('All detected text converted to editable layers');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Batch conversion failed');
    } finally {
      setIsLoading(false);
    }
  };

  // Erase segmented Lasso/SAM object cleanly with border texture synthesis
  const handleEraseSegmentedObject = async () => {
    if (!segmentedObject || !baseDataUrl) return;
    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage('Removing object with texture-preserving fill...');
    try {
      const baseBlob = await dataUrlToBlob(baseDataUrl);
      const maskBlob = await dataUrlToBlob(segmentedObject.mask_data_url);
      const res = await inpaintErase(baseBlob, [], 3, maskBlob);
      if (!res.success) {
        setErrorBanner(res.error || 'Object erasure failed');
        return;
      }
      await updateBaseImageWithHistory(res.image_data_url);
      clearCanvasOverlays('sam-box');
      setSegmentedObject(null);
      setStatusMessage('Object erased cleanly');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Object erasure error');
    } finally {
      setIsLoading(false);
    }
  };

  // Detach segmented object into a movable canvas layer
  const handleDetachSegmentedObject = async () => {
    if (!segmentedObject || !baseDataUrl || !fabricRef.current) return;
    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage('Detaching object to floating layer...');
    try {
      const baseBlob = await dataUrlToBlob(baseDataUrl);
      const maskBlob = await dataUrlToBlob(segmentedObject.mask_data_url);
      const inpaintRes = await inpaintErase(baseBlob, [], 3, maskBlob);
      if (!inpaintRes.success) {
        setErrorBanner(inpaintRes.error || 'Failed to clear object background');
        return;
      }
      await updateBaseImageWithHistory(inpaintRes.image_data_url);

      const [bx, by] = segmentedObject.bbox;
      const cutoutImg = await FabricImage.fromURL(segmentedObject.cutout_data_url);
      cutoutImg.set({
        left: bx,
        top: by,
        originX: 'left',
        originY: 'top',
        objectCaching: false,
      });
      (cutoutImg as TaggedFabricObject).customKind = 'user-image';

      const canvas = fabricRef.current;
      clearCanvasOverlays('sam-box');
      canvas.add(cutoutImg);
      canvas.setActiveObject(cutoutImg);
      setSegmentedObject(null);
      setActiveTool('select');
      canvas.renderAll();
      setStatusMessage('Object detached — drag or resize freely');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Failed to detach object');
    } finally {
      setIsLoading(false);
    }
  };

  // Replace segmented object with a newly uploaded photo
  const handleReplaceWithPhoto = async (
    file: File,
    targetBbox?: [number, number, number, number],
    maskDataUrl?: string
  ) => {
    if (!fabricRef.current || !baseDataUrl) return;
    setIsLoading(true);
    setErrorBanner(null);
    setStatusMessage('Stripping background with rembg...');
    try {
      const rembgRes = await removeBackground(file);
      if (!rembgRes.success) {
        setErrorBanner(rembgRes.error || 'Background removal failed');
        return;
      }

      if (maskDataUrl) {
        const baseBlob = await dataUrlToBlob(baseDataUrl);
        const maskBlob = await dataUrlToBlob(maskDataUrl);
        const inpaintRes = await inpaintErase(baseBlob, [], 3, maskBlob);
        if (inpaintRes.success) {
          await updateBaseImageWithHistory(inpaintRes.image_data_url);
        }
      }

      const newImg = await FabricImage.fromURL(rembgRes.data_url);
      const nw = newImg.width || 200;
      const nh = newImg.height || 200;

      if (targetBbox) {
        const [bx, by, bw, bh] = targetBbox;
        const scale = Math.min(bw / nw, bh / nh);
        newImg.set({
          left: bx + (bw - nw * scale) / 2,
          top: by + (bh - nh * scale) / 2,
          scaleX: scale,
          scaleY: scale,
          originX: 'left',
          originY: 'top',
          objectCaching: false,
        });
      } else {
        const targetW = Math.min(nw, Math.max(120, imageSize.width * 0.35));
        const scale = targetW / nw;
        newImg.set({
          left: Math.max(10, (imageSize.width - nw * scale) / 2),
          top: Math.max(10, (imageSize.height - nh * scale) / 2),
          scaleX: scale,
          scaleY: scale,
          originX: 'left',
          originY: 'top',
          objectCaching: false,
        });
      }

      (newImg as TaggedFabricObject).customKind = 'user-image';
      const canvas = fabricRef.current;
      clearCanvasOverlays('sam-box');
      setSegmentedObject(null);
      canvas.add(newImg);
      canvas.setActiveObject(newImg);
      setActiveTool('select');
      canvas.renderAll();
      setStatusMessage('Cutout inserted — drag corners to fine-tune');
    } catch (err: any) {
      setErrorBanner(err?.message || 'Photo replacement failed');
    } finally {
      setIsLoading(false);
    }
  };

  // Add a fresh custom editable text box centered horizontally
  const handleAddNewText = () => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const fontSize = Math.max(18, Math.round(imageSize.height * 0.045));
    const textObj = new IText('New Text', {
      left: imageSize.width / 2,
      top: imageSize.height * 0.25,
      originX: 'center',
      originY: 'center',
      textAlign: 'center',
      fontFamily: 'Montserrat',
      fontSize,
      fill: '#ffffff',
      fontWeight: 'bold',
      objectCaching: false,
    }) as TaggedFabricObject & IText;
    textObj.customKind = 'user-text';
    canvas.add(textObj);
    canvas.setActiveObject(textObj);
    setActiveTool('select');
    syncSelectedObjectProps(textObj);
    canvas.renderAll();
  };

  // Insert generated barcode or QR code onto canvas
  const handleInsertBarcode = async (dataUrl: string) => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const img = await FabricImage.fromURL(dataUrl);
    const iw = img.width || 200;
    const targetW = Math.min(iw, Math.max(140, imageSize.width * 0.3));
    const scale = targetW / iw;
    img.set({
      left: Math.max(20, (imageSize.width - iw * scale) / 2),
      top: Math.max(20, imageSize.height * 0.65),
      scaleX: scale,
      scaleY: scale,
      originX: 'left',
      originY: 'top',
      objectCaching: false,
    });
    (img as TaggedFabricObject).customKind = 'user-barcode';
    canvas.add(img);
    canvas.setActiveObject(img);
    setActiveTool('select');
    canvas.renderAll();
    setStatusMessage('Scannable code added — position and scale as needed');
  };

  const handleSyncCanvasText = () => {
    const canvas = fabricRef.current;
    const parts: string[] = [];
    if (canvas) {
      canvas.getObjects().forEach((o) => {
        if (o instanceof IText && o.text?.trim()) {
          parts.push(o.text.trim());
        }
      });
    }
    ocrBlocks.forEach((b) => {
      if (b.text.trim()) parts.push(b.text.trim());
    });
    return parts.join(' | ');
  };

  const handleChangeTextProp = (prop: string, value: any) => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const active = canvas.getActiveObject();
    if (!(active instanceof IText)) return;

    committedStyleSnapshotRef.current = null;
    hoverCandidateKeyRef.current = null;

    if (prop === 'fontSize') {
      active.set({ fontSize: value, scaleX: 1, scaleY: 1 });
    } else if (prop === 'strokeWidth') {
      const wVal = Math.max(0, Math.min(4, Number(value) || 0));
      const fillCol = typeof active.fill === 'string' ? active.fill : '#000000';
      active.set({
        strokeWidth: wVal,
        stroke: wVal > 0 ? fillCol : null,
        strokeLineJoin: 'round',
        paintFirst: 'stroke',
        dirty: true,
      });
      const tagged = active as TaggedFabricObject & IText;
      if (lockOriginalBounds && tagged.ocrMeta) {
        fitITextToBlockBox(
          active,
          tagged.ocrMeta.bbox,
          tagged.ocrMeta.inkHeight,
          tagged.ocrMeta.isCenteredOnCard,
          tagged.ocrMeta.angle
        );
      }
    } else if (prop === 'fill') {
      active.set('fill', value);
      if ((active.strokeWidth || 0) > 0) {
        active.set('stroke', value);
      }
    } else if (prop === 'fontWeight') {
      active.set('fontWeight', value);
      const tagged = active as TaggedFabricObject & IText;
      void ensureGoogleFontLoaded(
        active.fontFamily || 'Inter',
        String(value),
        active.fontStyle === 'italic' ? 'italic' : 'normal',
        active.text || undefined
      ).then(() => {
        if (lockOriginalBounds && tagged.ocrMeta) {
          fitITextToBlockBox(
            active,
            tagged.ocrMeta.bbox,
            tagged.ocrMeta.inkHeight,
            tagged.ocrMeta.isCenteredOnCard,
            tagged.ocrMeta.angle
          );
        }
        active.set('dirty', true);
        canvas.requestRenderAll();
        syncSelectedObjectProps(active);
      });
    } else if (prop === 'fontFamily') {
      active.set('fontFamily', value);
      void ensureGoogleFontLoaded(
        String(value),
        String(active.fontWeight || '400'),
        active.fontStyle === 'italic' ? 'italic' : 'normal',
        active.text || undefined
      ).then(() => {
        active.set('dirty', true);
        canvas.requestRenderAll();
      });
    } else {
      active.set(prop as keyof IText, value);
    }
    canvas.renderAll();
    syncSelectedObjectProps(active);
  };

  const applyCandidateToActiveText = async (
    cand: { fontFamily: string; fontWeight: string; fontStyle: 'normal' | 'italic' },
    expectedHoverKey: string | null
  ) => {
    const canvas = fabricRef.current;
    if (!canvas) return;
    const active = canvas.getActiveObject();
    if (!(active instanceof IText)) return;

    await ensureGoogleFontLoaded(cand.fontFamily, cand.fontWeight, cand.fontStyle, active.text || undefined);
    // Abort stale async font load if user hovered elsewhere or left before font finished downloading
    if (expectedHoverKey !== null && hoverCandidateKeyRef.current !== expectedHoverKey) {
      return;
    }

    const tagged = active as TaggedFabricObject & IText;
    active.set({
      fontFamily: cand.fontFamily,
      fontWeight: cand.fontWeight,
      fontStyle: cand.fontStyle,
      dirty: true,
    });

    if (lockOriginalBounds && tagged.ocrMeta) {
      fitITextToBlockBox(
        active,
        tagged.ocrMeta.bbox,
        tagged.ocrMeta.inkHeight,
        tagged.ocrMeta.isCenteredOnCard,
        tagged.ocrMeta.angle
      );
    }

    canvas.requestRenderAll();
    if (expectedHoverKey === null) {
      syncSelectedObjectProps(active);
    }
  };

  const handlePreviewFontCandidate = (cand: FontCandidate) => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (!canvas || !(active instanceof IText)) return;

    const key = `${cand.fontFamily}-${cand.fontWeight}-${cand.fontStyle}`;
    hoverCandidateKeyRef.current = key;

    if (!committedStyleSnapshotRef.current) {
      committedStyleSnapshotRef.current = {
        fontFamily: active.fontFamily || 'Inter',
        fontWeight: String(active.fontWeight || '400'),
        fontStyle: String(active.fontStyle || 'normal'),
        fontSize: active.fontSize || 24,
        charSpacing: active.charSpacing || 0,
        strokeWidth: active.strokeWidth || 0,
        stroke: typeof active.stroke === 'string' ? active.stroke : null,
        scaleX: active.scaleX || 1,
        scaleY: active.scaleY || 1,
        left: active.left || 0,
        top: active.top || 0,
      };
    }

    void applyCandidateToActiveText(cand, key);
  };

  const handleRevertFontPreview = () => {
    hoverCandidateKeyRef.current = null;
    const snap = committedStyleSnapshotRef.current;
    committedStyleSnapshotRef.current = null;
    if (!snap) return;

    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (!canvas || !(active instanceof IText)) return;

    active.set({
      fontFamily: snap.fontFamily,
      fontWeight: snap.fontWeight,
      fontStyle: snap.fontStyle,
      fontSize: snap.fontSize,
      charSpacing: snap.charSpacing,
      strokeWidth: snap.strokeWidth,
      stroke: snap.stroke,
      scaleX: snap.scaleX,
      scaleY: snap.scaleY,
      left: snap.left,
      top: snap.top,
      dirty: true,
    });
    active.setCoords();
    canvas.requestRenderAll();
  };

  const handleSelectFontCandidate = (cand: FontCandidate) => {
    hoverCandidateKeyRef.current = null;
    committedStyleSnapshotRef.current = null;
    void applyCandidateToActiveText(cand, null);
    setStatusMessage(`Applied ${cand.fontFamily} (${cand.fontWeight} ${cand.fontStyle})`);
  };

  const sampleLoupeAtClientPoint = (clientX: number, clientY: number) => {
    const wrapper = canvasWrapperRef.current;
    const sampler = baseSamplerCanvasRef.current;
    if (!wrapper || !sampler) return null;
    const sCtx = sampler.getContext('2d', { willReadFrequently: true });
    if (!sCtx) return null;

    const rect = wrapper.getBoundingClientRect();
    const curZoom = Math.max(0.05, zoomRef.current);
    const imgX = Math.max(0, Math.min(sampler.width - 1, Math.floor((clientX - rect.left) / curZoom)));
    const imgY = Math.max(0, Math.min(sampler.height - 1, Math.floor((clientY - rect.top) / curZoom)));

    const r = 3; // 7x7 magnifier grid
    const px = sCtx.getImageData(imgX, imgY, 1, 1).data;
    const toHex = (rr: number, gg: number, bb: number) =>
      `#${rr.toString(16).padStart(2, '0')}${gg.toString(16).padStart(2, '0')}${bb.toString(16).padStart(2, '0')}`;
    const centerHex = toHex(px[0], px[1], px[2]);

    const patch: string[] = [];
    for (let dy = -r; dy <= r; dy++) {
      for (let dx = -r; dx <= r; dx++) {
        const sx = Math.max(0, Math.min(sampler.width - 1, imgX + dx));
        const sy = Math.max(0, Math.min(sampler.height - 1, imgY + dy));
        const d = sCtx.getImageData(sx, sy, 1, 1).data;
        patch.push(toHex(d[0], d[1], d[2]));
      }
    }
    return { clientX, clientY, imgX, imgY, hex: centerHex, patch };
  };

  const handleActivateEyedropper = async () => {
    if (baseSamplerCanvasRef.current) {
      setIsLoupeActive((prev) => {
        const next = !prev;
        if (!next) setLoupePreview(null);
        setStatusMessage(
          next
            ? 'Eyedropper Loupe active — click any pixel on the card to sample its exact color'
            : 'Eyedropper cancelled'
        );
        return next;
      });
      return;
    }

    const EyeDropperCtor = (window as unknown as { EyeDropper?: new () => { open: () => Promise<{ sRGBHex: string }> } }).EyeDropper;
    if (EyeDropperCtor) {
      try {
        const result = await new EyeDropperCtor().open();
        handleChangeTextProp('fill', result.sRGBHex);
        setCustomColors((prev) => Array.from(new Set([result.sRGBHex.toLowerCase(), ...prev])).slice(0, 12));
      } catch {
        // User cancelled screen eyedropper
      }
    }
  };

  const collectDesignColors = (): string[] => {
    const colors: string[] = [];
    if (activeTextProps?.fill) colors.push(activeTextProps.fill);
    const canvas = fabricRef.current;
    if (canvas) {
      canvas.getObjects().forEach((o) => {
        if (o instanceof IText && typeof o.fill === 'string') {
          colors.push(o.fill);
        }
      });
    }
    ocrBlocks.forEach((b) => {
      if (b.color) colors.push(b.color);
    });
    customColors.forEach((c) => colors.push(c));
    return Array.from(new Set(colors.map((c) => c.toLowerCase())));
  };

  // One-click Axis Center Alignment
  const handleCenterHorizontal = () => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (!canvas || !active || !imageSize.width) return;
    const curCenter = active.getCenterPoint();
    active.setPositionByOrigin(new Point(imageSize.width / 2, curCenter.y), 'center', 'center');
    active.setCoords();
    canvas.renderAll();
    syncSelectedObjectProps(active);
  };

  const handleCenterVertical = () => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (!canvas || !active || !imageSize.height) return;
    const curCenter = active.getCenterPoint();
    active.setPositionByOrigin(new Point(curCenter.x, imageSize.height / 2), 'center', 'center');
    active.setCoords();
    canvas.renderAll();
    syncSelectedObjectProps(active);
  };

  const handleBringForward = () => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (canvas && active) {
      canvas.bringObjectForward(active);
      canvas.renderAll();
    }
  };

  const handleSendBackward = () => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (canvas && active) {
      canvas.sendObjectBackwards(active);
      canvas.renderAll();
    }
  };

  const handleDeleteSelected = () => {
    const canvas = fabricRef.current;
    const active = canvas?.getActiveObject();
    if (canvas && active) {
      canvas.remove(active);
      canvas.discardActiveObject();
      setActiveTextProps(null);
      setHasSelectedLayer(false);
      canvas.renderAll();
    }
  };

  const exportWithCleanCanvas = (exporter: (canvas: Canvas, w: number, h: number) => void) => {
    const canvas = fabricRef.current;
    if (!canvas || !imageSize.width || !imageSize.height) return;

    const hiddenOverlays: FabricObject[] = [];
    canvas.discardActiveObject();
    canvas.forEachObject((o) => {
      const t = o as TaggedFabricObject;
      if (
        (t.customKind === 'ocr-box' ||
          t.customKind === 'sam-box' ||
          t.customKind === 'erase-draft' ||
          t.customKind === 'lasso-draft' ||
          t.customKind === 'guide-line' ||
          t.customKind === 'snap-guide') &&
        o.visible
      ) {
        o.visible = false;
        hiddenOverlays.push(o);
      }
    });

    canvas.renderAll();

    try {
      exporter(canvas, imageSize.width, imageSize.height);
    } finally {
      hiddenOverlays.forEach((o) => {
        o.visible = true;
      });
      canvas.renderAll();
    }
  };

  const handleExportPNG = () => {
    exportWithCleanCanvas((canvas) => {
      const dataUrl = canvas.toDataURL({ format: 'png', quality: 1, multiplier: 1 });
      const link = document.createElement('a');
      link.download = 'edited-template-hq.png';
      link.href = dataUrl;
      link.click();
    });
  };

  const handleExportSVG = () => {
    exportWithCleanCanvas((canvas) => {
      const svg = canvas.toSVG();
      const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' });
      const url = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.download = 'edited-template.svg';
      link.href = url;
      link.click();
      URL.revokeObjectURL(url);
    });
  };

  const handleExportPDF = () => {
    exportWithCleanCanvas((canvas, w, h) => {
      const dataUrl = canvas.toDataURL({ format: 'png', quality: 1, multiplier: 1 });
      const orientation = w >= h ? 'landscape' : 'portrait';
      const pdf = new jsPDF({
        orientation,
        unit: 'px',
        format: [w, h],
        hotfixes: ['px_scaling'],
      });
      pdf.addImage(dataUrl, 'PNG', 0, 0, w, h, undefined, 'NONE');
      pdf.save('edited-template-hq.pdf');
    });
  };

  const selectedOcrBlock = ocrBlocks.find((b) => b.id === selectedOcrId) || null;

  return (
    <div className="h-screen w-screen flex flex-col bg-slate-950 text-slate-100 overflow-hidden">
      <TopNavbar
        onUploadImage={handleUploadImage}
        onExportPNG={handleExportPNG}
        onExportPDF={handleExportPDF}
        onExportSVG={handleExportSVG}
        onZoomIn={() => setZoom((z) => Math.min(3, Math.round((z + 0.15) * 100) / 100))}
        onZoomOut={() => setZoom((z) => Math.max(0.1, Math.round((z - 0.15) * 100) / 100))}
        onZoomReset={() => {
          if (baseDataUrl) void applyBackgroundToCanvas(baseDataUrl, true);
        }}
        zoomLevel={zoom}
        statusMessage={statusMessage}
        isLoading={isLoading}
        hasImage={Boolean(baseDataUrl)}
        showCenterGuides={showCenterGuides}
        onToggleCenterGuides={() => setShowCenterGuides((v) => !v)}
      />

      {errorBanner && (
        <div className="bg-red-950/80 border-b border-red-800/60 px-4 py-2 text-xs text-red-200 flex items-center justify-between z-20">
          <div className="flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-red-400" />
            <span>{errorBanner}</span>
          </div>
          <button
            onClick={() => setErrorBanner(null)}
            className="text-red-300 hover:text-white underline text-[11px]"
          >
            Dismiss
          </button>
        </div>
      )}

      <div className="flex-1 flex overflow-hidden">
        <ToolSidebar
          activeTool={activeTool}
          onSelectTool={handleSelectTool}
          hasImage={Boolean(baseDataUrl)}
          onOpenBarcodeModal={() => {
            setBarcodeInitPayload(undefined);
            setBarcodeInitType(undefined);
            setIsBarcodeModalOpen(true);
          }}
          onUploadReplacementPhoto={(file) => {
            void handleReplaceWithPhoto(file);
          }}
          onAddNewText={handleAddNewText}
          samMode={samMode}
          onChangeSamMode={setSamMode}
        />

        {/* Center Canvas Workspace: Right-click drag / Space+drag / WASD or Arrows pan smoothly */}
        <main
          ref={canvasContainerRef}
          onContextMenu={(e) => e.preventDefault()}
          onMouseDownCapture={handleContainerMouseDownCapture}
          className={`flex-1 relative bg-slate-950 overflow-auto flex p-6 ${
            isPanningUI ? 'cursor-grabbing select-none' : ''
          }`}
          style={{
            backgroundImage:
              'radial-gradient(circle at 1px 1px, rgba(148, 163, 184, 0.12) 1px, transparent 0)',
            backgroundSize: '24px 24px',
          }}
        >
          {/* Floating Undo Background Bar */}
          {baseDataUrl && baseHistory.length > 0 && (
            <button
              onClick={handleUndoBackground}
              className="fixed bottom-4 left-1/2 -translate-x-1/2 z-20 flex items-center gap-1.5 px-3.5 py-2 rounded-full bg-slate-900/95 border border-slate-700 text-xs font-medium text-slate-200 hover:bg-slate-800 shadow-xl backdrop-blur"
            >
              <Undo2 className="w-3.5 h-3.5 text-cyan-400" />
              <span>Undo Background Edit ({baseHistory.length})</span>
            </button>
          )}

          {/* Hidden input for replacing a Lasso/SAM-segmented object */}
          <input
            ref={replacePhotoInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file && segmentedObject) {
                void handleReplaceWithPhoto(file, segmentedObject.bbox, segmentedObject.mask_data_url);
              }
              e.target.value = '';
            }}
          />

          {/* Empty State Landing Card */}
          {!baseDataUrl && (
            <div className="m-auto max-w-lg w-full bg-slate-900/90 border border-slate-800 rounded-2xl p-8 text-center shadow-2xl space-y-5">
              <div className="w-14 h-14 rounded-2xl bg-gradient-to-br from-cyan-500/20 to-blue-600/20 border border-cyan-500/30 flex items-center justify-center mx-auto">
                <Sparkles className="w-7 h-7 text-cyan-400" />
              </div>
              <div>
                <h1 className="text-xl font-bold text-white mb-2">
                  AI Visual Template & Document Editor
                </h1>
                <p className="text-xs text-slate-400 leading-relaxed">
                  Upload any membership card, certificate, poster, or document. Detect text coordinates, erase text cleanly without touching background texture, draw a Smart Lasso around objects to isolate or swap them, and generate matching scannable barcodes.
                </p>
              </div>

              <div className="grid grid-cols-3 gap-2 text-left">
                <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/80">
                  <Type className="w-4 h-4 text-cyan-400 mb-1.5" />
                  <div className="text-[11px] font-semibold text-white">OCR Text Edit</div>
                  <div className="text-[10px] text-slate-500">Preserves texture & center</div>
                </div>
                <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/80">
                  <Wand2 className="w-4 h-4 text-emerald-400 mb-1.5" />
                  <div className="text-[11px] font-semibold text-white">Smart Lasso</div>
                  <div className="text-[10px] text-slate-500">Draw loop to cut/erase</div>
                </div>
                <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800/80">
                  <QrCode className="w-4 h-4 text-amber-400 mb-1.5" />
                  <div className="text-[11px] font-semibold text-white">Live Barcodes</div>
                  <div className="text-[10px] text-slate-500">Code 128 & QR sync</div>
                </div>
              </div>

              <input
                ref={emptyUploadInputRef}
                type="file"
                accept="image/*"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) void handleUploadImage(file);
                }}
              />
              <button
                onClick={() => emptyUploadInputRef.current?.click()}
                className="w-full py-3 rounded-xl bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 text-sm font-semibold text-white shadow-lg shadow-cyan-600/20 flex items-center justify-center gap-2 transition-all"
              >
                <Upload className="w-4 h-4" />
                <span>Upload Card or Image</span>
              </button>
            </div>
          )}

          {/* Fabric.js Canvas Surface */}
          <div
            ref={canvasWrapperRef}
            className={`${
              baseDataUrl ? 'relative m-auto shadow-2xl ring-1 ring-slate-700/80 bg-white flex-shrink-0' : 'hidden'
            }`}
          >
            <canvas ref={canvasElRef} />

            {/* Hold to Peek Original Pre-Edit Pixel Patch Overlay */}
            {isPeekingOriginal && activeTextMeta?.originalPatchDataUrl && (
              <img
                src={activeTextMeta.originalPatchDataUrl}
                alt="Original text snapshot"
                className="absolute z-20 pointer-events-none select-none shadow-sm ring-1 ring-cyan-400/80"
                style={{
                  left: `${activeTextMeta.originalPatchRect[0] * zoom}px`,
                  top: `${activeTextMeta.originalPatchRect[1] * zoom}px`,
                  width: `${activeTextMeta.originalPatchRect[2] * zoom}px`,
                  height: `${activeTextMeta.originalPatchRect[3] * zoom}px`,
                  imageRendering: zoom >= 2 ? 'pixelated' : 'auto',
                }}
              />
            )}

            {/* Interactive Canvas Pixel Loupe Overlay (samples native pixels without deselecting text) */}
            {isLoupeActive && (
              <div
                className="absolute inset-0 z-30 cursor-crosshair"
                onMouseMove={(e) => {
                  const info = sampleLoupeAtClientPoint(e.clientX, e.clientY);
                  if (info) setLoupePreview(info);
                }}
                onMouseLeave={() => setLoupePreview(null)}
                onClick={(e) => {
                  e.preventDefault();
                  e.stopPropagation();
                  const info = sampleLoupeAtClientPoint(e.clientX, e.clientY);
                  if (info) {
                    handleChangeTextProp('fill', info.hex);
                    setCustomColors((prev) => Array.from(new Set([info.hex, ...prev])).slice(0, 12));
                    setStatusMessage(`Sampled exact pixel color ${info.hex.toUpperCase()}`);
                  }
                  setIsLoupeActive(false);
                  setLoupePreview(null);
                }}
                onContextMenu={(e) => {
                  e.preventDefault();
                  setIsLoupeActive(false);
                  setLoupePreview(null);
                }}
              />
            )}
          </div>

          {/* Floating Magnifier Loupe HUD */}
          {isLoupeActive && loupePreview && (
            <div
              className="fixed z-50 pointer-events-none flex flex-col items-center gap-1.5"
              style={{
                left: Math.min(window.innerWidth - 130, loupePreview.clientX + 20),
                top: Math.max(16, loupePreview.clientY - 110),
              }}
            >
              <div className="w-24 h-24 rounded-full border-2 border-white shadow-2xl overflow-hidden grid grid-cols-7 grid-rows-7 bg-slate-900 ring-2 ring-slate-900/80">
                {loupePreview.patch.map((cellHex, idx) => (
                  <div
                    key={idx}
                    style={{ backgroundColor: cellHex }}
                    className={idx === 24 ? 'ring-1 ring-white z-10' : ''}
                  />
                ))}
              </div>
              <div className="px-2 py-0.5 rounded-full bg-slate-950/95 border border-slate-700 text-[11px] font-mono text-white flex items-center gap-1.5 shadow-lg">
                <span
                  className="w-3 h-3 rounded-full border border-slate-500"
                  style={{ backgroundColor: loupePreview.hex }}
                />
                <span className="uppercase">{loupePreview.hex}</span>
              </div>
            </div>
          )}
        </main>

        {/* Right Contextual Inspector */}
        {activeTextProps && isColorPanelOpen ? (
          <CanvaColorPanel
            activeColor={activeTextProps.fill}
            designColors={collectDesignColors()}
            photoColors={photoColors}
            photoThumbUrl={baseDataUrl}
            isLoupeActive={isLoupeActive}
            onChangeColor={(hex) => {
              handleChangeTextProp('fill', hex);
              setCustomColors((prev) => Array.from(new Set([hex.toLowerCase(), ...prev])).slice(0, 12));
            }}
            onActivateEyedropper={() => void handleActivateEyedropper()}
            onClose={() => {
              setIsColorPanelOpen(false);
              setIsLoupeActive(false);
              setLoupePreview(null);
            }}
          />
        ) : activeTextProps ? (
          <TextPropertiesPanel
            activeText={activeTextProps}
            textMeta={activeTextMeta}
            lockOriginalBounds={lockOriginalBounds}
            isPeekingOriginal={isPeekingOriginal}
            onToggleLockBounds={() => setLockOriginalBounds((v) => !v)}
            onPeekOriginalChange={setIsPeekingOriginal}
            onSelectFontCandidate={handleSelectFontCandidate}
            onPreviewFontCandidate={handlePreviewFontCandidate}
            onRevertFontPreview={handleRevertFontPreview}
            onChangeTextProp={handleChangeTextProp}
            onOpenColorPanel={() => setIsColorPanelOpen(true)}
            onBringForward={handleBringForward}
            onSendBackward={handleSendBackward}
            onDeleteSelected={handleDeleteSelected}
            onCenterHorizontal={handleCenterHorizontal}
            onCenterVertical={handleCenterVertical}
          />
        ) : baseDataUrl ? (
          <aside className="w-72 bg-slate-900 border-l border-slate-800 p-4 overflow-y-auto select-none space-y-4 z-10">
            {/* Image Resolution Badge */}
            {imageSize.width > 0 && (
              <div className="flex items-center justify-between px-2.5 py-1.5 rounded-lg bg-slate-950/70 border border-slate-800 text-[10px] text-slate-400">
                <span>Native Resolution</span>
                <span className="font-mono text-cyan-400 font-semibold">
                  {imageSize.width} × {imageSize.height} px
                </span>
              </div>
            )}

            {/* Selected Layer Quick Actions (Non-text objects like barcodes/photos) */}
            {hasSelectedLayer && (
              <div className="p-3 rounded-xl bg-slate-950/70 border border-slate-800 space-y-2">
                <div className="text-xs font-bold text-white flex items-center justify-between">
                  <span className="flex items-center gap-1.5">
                    <Layers className="w-3.5 h-3.5 text-cyan-400" />
                    Selected Layer
                  </span>
                  <button
                    onClick={handleDeleteSelected}
                    className="p-1 text-slate-400 hover:text-red-400 rounded"
                    title="Delete layer"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={handleCenterHorizontal}
                    className="py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-[11px] text-cyan-300 border border-cyan-500/30 flex items-center justify-center gap-1"
                  >
                    <AlignHorizontalJustifyCenter className="w-3 h-3" />
                    <span>Center X</span>
                  </button>
                  <button
                    onClick={handleCenterVertical}
                    className="py-1.5 rounded-lg bg-cyan-500/10 hover:bg-cyan-500/20 text-[11px] text-cyan-300 border border-cyan-500/30 flex items-center justify-center gap-1"
                  >
                    <AlignVerticalJustifyCenter className="w-3 h-3" />
                    <span>Center Y</span>
                  </button>
                  <button
                    onClick={handleBringForward}
                    className="py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-200 border border-slate-700"
                  >
                    Bring Forward
                  </button>
                  <button
                    onClick={handleSendBackward}
                    className="py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-[11px] text-slate-200 border border-slate-700"
                  >
                    Send Backward
                  </button>
                </div>
              </div>
            )}

            {/* Lasso / SAM Segmented Object Card */}
            {segmentedObject && (
              <div className="p-3.5 rounded-xl bg-emerald-950/30 border border-emerald-500/30 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-emerald-300 flex items-center gap-1.5">
                    <Sparkles className="w-3.5 h-3.5" />
                    Segmented Object
                  </span>
                  <button
                    onClick={() => {
                      clearCanvasOverlays('sam-box');
                      setSegmentedObject(null);
                    }}
                    className="text-[10px] text-slate-400 hover:text-white"
                  >
                    Clear
                  </button>
                </div>

                <div
                  className="h-28 rounded-lg border border-slate-800 flex items-center justify-center p-2"
                  style={{
                    backgroundImage:
                      'linear-gradient(45deg, #1e293b 25%, transparent 25%), linear-gradient(-45deg, #1e293b 25%, transparent 25%), linear-gradient(45deg, transparent 75%, #1e293b 75%), linear-gradient(-45deg, transparent 75%, #1e293b 75%)',
                    backgroundSize: '14px 14px',
                    backgroundPosition: '0 0, 0 7px, 7px -7px, -7px 0',
                  }}
                >
                  <img
                    src={segmentedObject.cutout_data_url}
                    alt="Segmented cutout"
                    className="max-h-full max-w-full object-contain"
                  />
                </div>

                <div className="space-y-1.5">
                  <button
                    onClick={() => replacePhotoInputRef.current?.click()}
                    className="w-full py-2 px-3 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-xs font-semibold text-white flex items-center justify-center gap-1.5 transition-colors"
                  >
                    <UserPlus className="w-3.5 h-3.5" />
                    <span>Replace With New Photo</span>
                  </button>
                  <button
                    onClick={handleDetachSegmentedObject}
                    className="w-full py-1.5 px-3 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-slate-200 border border-slate-700 transition-colors"
                  >
                    Detach as Movable Layer
                  </button>
                  <button
                    onClick={handleEraseSegmentedObject}
                    className="w-full py-1.5 px-3 rounded-lg bg-rose-950/60 hover:bg-rose-900/70 text-xs font-medium text-rose-200 border border-rose-800/50 flex items-center justify-center gap-1.5 transition-colors"
                  >
                    <Eraser className="w-3.5 h-3.5" />
                    <span>Erase Object From Card</span>
                  </button>
                </div>
              </div>
            )}

            {/* Scanned Barcodes Result Card */}
            {scannedCodes.length > 0 && (
              <div className="p-3.5 rounded-xl bg-violet-950/30 border border-violet-500/30 space-y-2.5">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold text-violet-300 flex items-center gap-1.5">
                    <ScanLine className="w-3.5 h-3.5" />
                    Decoded Barcodes
                  </span>
                </div>
                {scannedCodes.map((code, idx) => (
                  <div key={idx} className="p-2.5 rounded-lg bg-slate-950/70 border border-slate-800 space-y-2">
                    <div className="text-[10px] font-bold text-violet-400 uppercase">{code.type}</div>
                    <div className="text-xs font-mono text-white break-all">{code.data}</div>
                    <button
                      onClick={() => {
                        setBarcodeInitPayload(code.data);
                        setBarcodeInitType(code.type.includes('QR') ? 'qr' : 'code128');
                        setIsBarcodeModalOpen(true);
                      }}
                      className="w-full py-1.5 rounded bg-amber-500/15 hover:bg-amber-500/25 text-amber-300 border border-amber-500/30 text-[11px] font-semibold"
                    >
                      Clone / Update This Code
                    </button>
                  </div>
                ))}
              </div>
            )}

            {/* Selected OCR Block Quick Inspector */}
            {selectedOcrBlock && (
              <div className="p-3.5 rounded-xl bg-cyan-950/30 border border-cyan-500/30 space-y-2.5">
                <div className="text-xs font-bold text-cyan-300">Selected Text Region</div>
                <div className="p-2 rounded-lg bg-slate-950/80 border border-slate-800 text-xs text-white font-medium break-words">
                  "{selectedOcrBlock.text}"
                </div>
                <div className="flex items-center gap-3 text-[10px] text-slate-400">
                  <span>Size: ~{selectedOcrBlock.fontSize}px ({selectedOcrBlock.fontWeight || 'normal'})</span>
                  <span className="flex items-center gap-1">
                    Color:
                    <span
                      className="inline-block w-3 h-3 rounded border border-slate-600"
                      style={{ backgroundColor: selectedOcrBlock.color }}
                    />
                  </span>
                </div>
                <div className="grid grid-cols-2 gap-1.5">
                  <button
                    onClick={() => void handleEditOcrBlock(selectedOcrBlock)}
                    className="py-1.5 px-2 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold flex items-center justify-center gap-1"
                  >
                    <Check className="w-3.5 h-3.5" />
                    <span>Edit Text</span>
                  </button>
                  <button
                    onClick={() => void handleEraseOcrBlock(selectedOcrBlock)}
                    className="py-1.5 px-2 rounded-lg bg-rose-950/60 hover:bg-rose-900/70 text-rose-200 border border-rose-800/50 text-xs font-semibold flex items-center justify-center gap-1"
                  >
                    <Eraser className="w-3.5 h-3.5" />
                    <span>Erase Only</span>
                  </button>
                </div>
              </div>
            )}

            {/* Detected OCR Text List */}
            <div className="space-y-2">
              <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-bold text-slate-300 uppercase tracking-wider">
                  Detected Text ({ocrBlocks.length})
                </span>
                <div className="flex items-center gap-2">
                  {baseDataUrl && (
                    <button
                      onClick={() => void runOCRDetection()}
                      className="text-[11px] font-medium text-slate-400 hover:text-cyan-300"
                      title="Scan the entire image at once"
                    >
                      Scan All
                    </button>
                  )}
                  {ocrBlocks.length > 0 && (
                    <button
                      onClick={() => void handleConvertAllOcrBlocks()}
                      className="text-[11px] font-semibold text-cyan-400 hover:text-cyan-300"
                    >
                      Edit All
                    </button>
                  )}
                </div>
              </div>

              {ocrBlocks.length === 0 ? (
                <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800/80 text-[11px] text-slate-500 leading-relaxed">
                  Select <strong className="text-slate-300">Detect Text</strong> and draw a loop around the text area you want to edit, or click <strong className="text-slate-300">Scan All</strong>.
                </div>
              ) : (
                <div className="space-y-1.5 max-h-[45vh] overflow-y-auto pr-1">
                  {ocrBlocks.map((block) => {
                    const isSel = block.id === selectedOcrId;
                    return (
                      <div
                        key={block.id}
                        onClick={() => setSelectedOcrId(block.id)}
                        className={`p-2 rounded-lg border cursor-pointer transition-all ${
                          isSel
                            ? 'bg-cyan-500/15 border-cyan-500/50'
                            : 'bg-slate-950/60 border-slate-800 hover:border-slate-700'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <span className="text-xs text-slate-100 font-medium truncate">
                            {block.text}
                          </span>
                          <span
                            className="w-2.5 h-2.5 rounded-full flex-shrink-0 border border-slate-700"
                            style={{ backgroundColor: block.color }}
                          />
                        </div>
                        <div className="flex items-center justify-between mt-1.5">
                          <span className="text-[10px] text-slate-500">
                            {block.fontSize}px · {block.fontWeight || 'normal'} · {Math.round(block.confidence * 100)}%
                          </span>
                          <div className="flex items-center gap-1">
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleEditOcrBlock(block);
                              }}
                              className="px-1.5 py-0.5 rounded bg-cyan-600/20 text-cyan-300 hover:bg-cyan-600 hover:text-white text-[10px] font-semibold"
                            >
                              Edit
                            </button>
                            <button
                              onClick={(e) => {
                                e.stopPropagation();
                                void handleEraseOcrBlock(block);
                              }}
                              className="px-1.5 py-0.5 rounded bg-rose-500/15 text-rose-300 hover:bg-rose-600 hover:text-white text-[10px] font-semibold"
                            >
                              Erase
                            </button>
                          </div>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          </aside>
        ) : null}
      </div>

      <BarcodeModal
        isOpen={isBarcodeModalOpen}
        onClose={() => setIsBarcodeModalOpen(false)}
        onInsertBarcode={(url) => void handleInsertBarcode(url)}
        initialPayload={barcodeInitPayload}
        initialType={barcodeInitType}
        onSyncCanvasText={handleSyncCanvasText}
      />
    </div>
  );
}

export default App;
