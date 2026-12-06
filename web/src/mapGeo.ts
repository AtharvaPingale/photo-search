// Pure geometry for the map view. Leaflet lets you pan past ±180°, the API doesn't.

export type BBox = { west: number; south: number; east: number; north: number };

export function wrapLon(lon: number): number {
  return lon >= -180 && lon <= 180 ? lon : ((((lon + 180) % 360) + 360) % 360) - 180;
}

const clampLat = (lat: number) => Math.min(90, Math.max(-90, lat));

/** The visible rectangle as the API wants it; west > east means it crosses the antimeridian. */
export function viewBBox(west: number, south: number, east: number, north: number): BBox {
  const wholeWorld = east - west >= 360;
  return {
    west: wholeWorld ? -180 : wrapLon(west),
    south: clampLat(south),
    east: wholeWorld ? 180 : wrapLon(east),
    north: clampLat(north),
  };
}

/** The copy of `lon` closest to the map centre, so pins show up on the world you're looking at. */
export function nearestLon(lon: number, center: number): number {
  return lon + Math.round((center - lon) / 360) * 360;
}

export function formatBBox(b: BBox): string {
  return [b.west, b.south, b.east, b.north].map((n) => +n.toFixed(5)).join(",");
}

export function parseBBox(s: string | null): BBox | null {
  const n = (s ?? "").split(",").map(Number);
  if (!s || n.length !== 4 || !n.every(Number.isFinite)) return null;
  const [west, south, east, north] = n;
  if (Math.abs(west) > 180 || Math.abs(east) > 180 || south < -90 || north > 90 || south > north) return null;
  return { west, south, east, north };
}

/** "lat,lon,zoom" from the page address, so Back returns to the same view. */
export function parseView(s: string | null): { lat: number; lon: number; zoom: number } | null {
  const n = (s ?? "").split(",").map(Number);
  if (!s || n.length !== 3 || !n.every(Number.isFinite) || Math.abs(n[0]) > 90) return null;
  return { lat: n[0], lon: n[1], zoom: n[2] };
}

/**
 * Country outlines that cross the antimeridian jump from +180 to -180, which draws a streak
 * across the whole map. Keep each ring's longitudes continuous instead.
 */
export function unwrapRing(ring: number[][]): number[][] {
  let prev: number | null = null;
  return ring.map(([lon, lat]) => {
    const x: number = prev === null ? lon : nearestLon(lon, prev);
    prev = x;
    return [x, lat];
  });
}
