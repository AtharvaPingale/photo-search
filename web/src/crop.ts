// Geometry for the "search this region" crop box. Everything is in normalised image
// coordinates (0..1 of the displayed image) so the box survives window resizes and the swap
// from the 2048 px display rendition to the full-resolution original.

export type Rect = { x: number; y: number; w: number; h: number };
export type Corner = "nw" | "ne" | "sw" | "se";

/** Smallest box the user can make, as a fraction of each side. Below this CLIP has nothing to look at. */
export const MIN = 0.08;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function initialRect(): Rect {
  return { x: 0.2, y: 0.2, w: 0.6, h: 0.6 };
}

/** Pointer position as a fraction of the image box, clamped to the image. */
export function toNorm(clientX: number, clientY: number, box: { left: number; top: number; width: number; height: number }) {
  if (box.width <= 0 || box.height <= 0) return { x: 0, y: 0 };
  return { x: clamp((clientX - box.left) / box.width, 0, 1), y: clamp((clientY - box.top) / box.height, 0, 1) };
}

/** Drag the whole box by (dx, dy); it stops at the image edge instead of squashing. */
export function moveRect(r: Rect, dx: number, dy: number): Rect {
  return { ...r, x: clamp(r.x + dx, 0, 1 - r.w), y: clamp(r.y + dy, 0, 1 - r.h) };
}

/** Drag one corner to (px, py); the opposite corner stays put and the box can't flip or shrink below MIN. */
export function resizeRect(r: Rect, corner: Corner, px: number, py: number): Rect {
  let left = r.x;
  let right = r.x + r.w;
  let top = r.y;
  let bottom = r.y + r.h;
  if (corner === "nw" || corner === "sw") left = clamp(px, 0, right - MIN);
  else right = clamp(px, left + MIN, 1);
  if (corner === "nw" || corner === "ne") top = clamp(py, 0, bottom - MIN);
  else bottom = clamp(py, top + MIN, 1);
  return { x: left, y: top, w: right - left, h: bottom - top };
}

/** The box in whole pixels of the source image: never empty, never outside it. */
export function sourceRect(r: Rect, natW: number, natH: number) {
  const sx = clamp(Math.round(r.x * natW), 0, Math.max(0, natW - 1));
  const sy = clamp(Math.round(r.y * natH), 0, Math.max(0, natH - 1));
  const sw = clamp(Math.round(r.w * natW), 1, natW - sx);
  const sh = clamp(Math.round(r.h * natH), 1, natH - sy);
  return { sx, sy, sw, sh };
}

/** Scale down so the longer side is at most maxSide (never up): CLIP resizes to 224 anyway. */
export function outputSize(sw: number, sh: number, maxSide = 768) {
  const k = Math.min(1, maxSide / Math.max(sw, sh));
  return { w: Math.max(1, Math.round(sw * k)), h: Math.max(1, Math.round(sh * k)) };
}
