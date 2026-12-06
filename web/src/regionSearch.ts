import { navigate } from "./router";

// A region cropped in the lightbox on some other page (an album, a memory...) has to reach the
// search page, which owns the image-search state. Files can't travel in a URL, so park it here
// and navigate; SearchPage takes it exactly once.
let pending: File | null = null;

export function startRegionSearch(file: File): void {
  pending = file;
  navigate("search", { region: String(Date.now()) }); // a fresh value, so repeat searches still change the route
}

export function takeRegionSearch(): File | null {
  const f = pending;
  pending = null;
  return f;
}
