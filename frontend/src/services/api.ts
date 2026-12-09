const API_BASE = import.meta.env.VITE_API_URL ?? 'http://127.0.0.1:8000';

export interface FontCandidate {
  fontFamily: string;
  fontWeight: string;
  fontStyle: 'normal' | 'italic';
  confidence: number;
}

export interface OCRBlock {
  id: string;
  text: string;
  confidence: number;
  polygon: [number, number][];
  bbox: [number, number, number, number]; // [min_x, min_y, width, height]
  inkHeight?: number;
  angle?: number;
  fontSize: number;
  color: string;
  colorCandidates?: string[];
  fontWeight?: string;
  fontStyle?: 'normal' | 'italic';
  fontFamily?: string;
  fontCategory?: string;
  underline?: boolean;
  fontCandidates?: FontCandidate[];
  inkCropDataUrl?: string | null;
}

export interface OCRResponse {
  success: boolean;
  image_width: number;
  image_height: number;
  text_count: number;
  blocks: OCRBlock[];
  error?: string;
}

export interface InpaintResponse {
  success: boolean;
  width: number;
  height: number;
  image_data_url: string;
  mask_data_url: string;
  error?: string;
}

export interface SegmentResponse {
  success: boolean;
  clicked: [number, number];
  bbox: [number, number, number, number];
  mask_data_url: string;
  cutout_data_url: string;
  error?: string;
}

export interface RembgResponse {
  success: boolean;
  width: number;
  height: number;
  data_url: string;
  error?: string;
}

export interface BarcodeResponse {
  success: boolean;
  type: string;
  text?: string;
  data?: string;
  width: number;
  height: number;
  data_url: string;
  error?: string;
}

export interface ScanBarcodeResponse {
  success: boolean;
  found_count: number;
  codes: {
    type: string;
    data: string;
    points: any[];
  }[];
  error?: string;
}

export async function detectOCR(
  file: File | Blob,
  polygon?: [number, number][]
): Promise<OCRResponse> {
  const formData = new FormData();
  formData.append('file', file);
  if (polygon && polygon.length >= 3) {
    formData.append(
      'polygon',
      JSON.stringify(polygon.map(([px, py]) => [Math.round(px), Math.round(py)]))
    );
  }
  const res = await fetch(`${API_BASE}/api/ocr/detect`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json();
}

export async function inpaintErase(
  file: File | Blob,
  regions: any[] = [],
  dilation: number = 4,
  mask?: Blob
): Promise<InpaintResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('regions', JSON.stringify(regions));
  formData.append('dilation', dilation.toString());
  if (mask) {
    formData.append('mask', mask, 'mask.png');
  }

  const res = await fetch(`${API_BASE}/api/inpaint/erase`, {
    method: 'POST',
    body: formData,
  });
  return res.json();
}

export async function segmentClick(
  file: File | Blob,
  x: number,
  y: number,
  padding: number = 160,
  mode: 'fast' | 'ai' | 'sam' = 'fast'
): Promise<SegmentResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('x', Math.round(x).toString());
  formData.append('y', Math.round(y).toString());
  formData.append('padding', padding.toString());
  formData.append('mode', mode);

  const res = await fetch(`${API_BASE}/api/segment/click`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json();
}

export async function segmentLasso(
  file: File | Blob,
  polygon: [number, number][],
  mode: 'smart' | 'ai' | 'exact' = 'smart'
): Promise<SegmentResponse> {
  const formData = new FormData();
  formData.append('file', file);
  formData.append('polygon', JSON.stringify(polygon.map(([px, py]) => [Math.round(px), Math.round(py)])));
  formData.append('mode', mode);

  const res = await fetch(`${API_BASE}/api/segment/lasso`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(`HTTP ${res.status}: ${await res.text()}`);
  return res.json();
}

export async function removeBackground(file: File | Blob): Promise<RembgResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/api/rembg/remove`, {
    method: 'POST',
    body: formData,
  });
  return res.json();
}

export async function generateBarcode(text: string, type: string = 'code128'): Promise<BarcodeResponse> {
  const res = await fetch(`${API_BASE}/api/barcode/generate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text, type }),
  });
  return res.json();
}

export async function generateQR(data: string, box_size: number = 10): Promise<BarcodeResponse> {
  const res = await fetch(`${API_BASE}/api/barcode/qr`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ data, box_size }),
  });
  return res.json();
}

export async function scanBarcode(file: File | Blob): Promise<ScanBarcodeResponse> {
  const formData = new FormData();
  formData.append('file', file);
  const res = await fetch(`${API_BASE}/api/barcode/scan`, {
    method: 'POST',
    body: formData,
  });
  return res.json();
}
