// SEMBLE: SEM-Based Learning for Exploring 3D structure. The mark is three isometric slabs under a probe.
export const NAME = "SEMBLE";
export const TAGLINE = "SEM-Based Learning for Exploring 3D structure";

// One slab of the stack: a rhombus top at height `ty` plus its two side faces (thickness 10).
const slab = (ty, top, left, right) => `
  <polygon points="10,${ty + 20} 50,${ty + 40} 50,${ty + 50} 10,${ty + 30}" fill="${left}"/>
  <polygon points="90,${ty + 20} 50,${ty + 40} 50,${ty + 50} 90,${ty + 30}" fill="${right}"/>
  <polygon points="50,${ty} 90,${ty + 20} 50,${ty + 40} 10,${ty + 20}" fill="${top}"/>`;

/** The mark as inline SVG. `probe` is the colour of the probe line (white on dark, near black on light). */
export function logoMark({ probe = "#ffffff", ring = "#141413", size = 30 } = {}) {
  return `<svg class="logo-mark" viewBox="0 0 100 124" height="${size}" width="${(size * 100) / 124}" role="img" aria-hidden="true" focusable="false">
    ${slab(74, "#555555", "#363636", "#161616")}
    ${slab(52, "#8c8c8c", "#6d6d6d", "#5a5a5a")}
    ${slab(30, "#f97316", "#d9540a", "#c2410c")}
    <line x1="50" y1="3" x2="50" y2="50" stroke="${probe}" stroke-width="4" stroke-linecap="round"/>
    <ellipse cx="50" cy="50" rx="11" ry="5.5" fill="none" stroke="${ring}" stroke-width="2.5"/>
    <circle cx="50" cy="50" r="3.6" fill="${ring}"/>
  </svg>`;
}

/** Mark plus the SEMBLE wordmark: SEM in the text colour, BLE in the brand orange. */
export function logoFull(opts) {
  return `${logoMark(opts)}<span class="logo-word"><span>SEM</span><span class="logo-ble">BLE</span></span>`;
}
