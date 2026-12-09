const SYSTEM_FONTS = new Set([
  'arial',
  'helvetica',
  'helvetica neue',
  'segoe ui',
  'calibri',
  'verdana',
  'tahoma',
  'georgia',
  'times new roman',
  'courier new',
  'impact',
  'sans-serif',
  'serif',
  'monospace',
]);

const injectedFamilies = new Set<string>();

function tryInjectStylesheet(href: string, key: string): Promise<boolean> {
  return new Promise((resolve) => {
    const link = document.createElement('link');
    link.rel = 'stylesheet';
    link.href = href;
    link.setAttribute('data-gfont', key);
    const timer = setTimeout(() => resolve(true), 900);
    link.onload = () => {
      clearTimeout(timer);
      resolve(true);
    };
    link.onerror = () => {
      clearTimeout(timer);
      link.remove();
      resolve(false);
    };
    document.head.appendChild(link);
  });
}

/**
 * Dynamically loads any Google Font family on demand via Google Fonts CSS2 API.
 * Prefers full continuous variable range (100..900) and automatically falls back
 * to discrete weight specs for non-variable fonts.
 */
export async function ensureGoogleFontLoaded(
  family: string,
  weight: string = '400',
  style: 'normal' | 'italic' = 'normal',
  sampleText?: string
): Promise<void> {
  const cleanFamily = family.trim();
  if (!cleanFamily) return;

  const lower = cleanFamily.toLowerCase();
  if (SYSTEM_FONTS.has(lower)) {
    try {
      await document.fonts.load(`${style} ${weight} 24px "${cleanFamily}"`, sampleText);
    } catch {
      // Ignore system font load errors
    }
    return;
  }

  if (!injectedFamilies.has(lower)) {
    injectedFamilies.add(lower);
    const encodedFamily = encodeURIComponent(cleanFamily).replace(/%20/g, '+');
    const existing = document.querySelector(`link[data-gfont="${lower}"]`);
    if (!existing) {
      const specs = [
        `:ital,wght@0,100..900;1,100..900`,
        `:ital,wght@0,100;0,200;0,300;0,400;0,500;0,600;0,700;0,800;0,900;1,400;1,700`,
        `:wght@400;700`,
        ``,
      ];
      for (const spec of specs) {
        const href = `https://fonts.googleapis.com/css2?family=${encodedFamily}${spec}&display=swap`;
        const ok = await tryInjectStylesheet(href, lower);
        if (ok) break;
      }
    }
  }

  try {
    await Promise.race([
      document.fonts.load(`${style} ${weight} 28px "${cleanFamily}"`, sampleText),
      new Promise<void>((r) => setTimeout(r, 700)),
    ]);
  } catch {
    // Proceed cleanly even if offline
  }
}
