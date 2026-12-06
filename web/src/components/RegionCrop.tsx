import { useCallback, useLayoutEffect, useRef, useState, type RefObject } from "react";

import { initialRect, moveRect, outputSize, resizeRect, sourceRect, toNorm, type Corner, type Rect } from "../crop";

type Drag = { kind: "move" | Corner; start: { x: number; y: number }; rect: Rect };
type Box = { left: number; top: number; width: number; height: number };

const CORNERS: Corner[] = ["nw", "ne", "sw", "se"];

// A draggable box over the lightbox image. "Search" crops that part of the picture in the
// browser and hands back a JPEG; nothing about the crop is sent anywhere except as the query.
export function RegionCrop({
  imgRef,
  onSearch,
  onCancel,
}: {
  imgRef: RefObject<HTMLImageElement | null>;
  onSearch: (file: File) => void;
  onCancel: () => void;
}) {
  const [rect, setRect] = useState<Rect>(initialRect);
  const [box, setBox] = useState<Box | null>(null);
  const [error, setError] = useState<string | null>(null);
  const layer = useRef<HTMLDivElement>(null);
  const drag = useRef<Drag | null>(null);

  // the layer sits exactly over the displayed image (the stage is its offset parent)
  const measure = useCallback(() => {
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth) {
      setBox({ left: img.offsetLeft, top: img.offsetTop, width: img.offsetWidth, height: img.offsetHeight });
    }
  }, [imgRef]);
  useLayoutEffect(() => {
    measure();
    const img = imgRef.current;
    img?.addEventListener("load", measure);
    window.addEventListener("resize", measure);
    return () => {
      img?.removeEventListener("load", measure);
      window.removeEventListener("resize", measure);
    };
  }, [measure, imgRef]);

  const point = (e: React.PointerEvent) => toNorm(e.clientX, e.clientY, layer.current!.getBoundingClientRect());
  const onDown = (e: React.PointerEvent) => {
    const kind = (e.target as HTMLElement).dataset.kind as Drag["kind"] | undefined;
    if (!kind || !layer.current) return;
    layer.current.setPointerCapture(e.pointerId);
    drag.current = { kind, start: point(e), rect };
    e.preventDefault();
  };
  const onMove = (e: React.PointerEvent) => {
    const d = drag.current;
    if (!d) return;
    const p = point(e);
    setRect(d.kind === "move" ? moveRect(d.rect, p.x - d.start.x, p.y - d.start.y) : resizeRect(d.rect, d.kind, p.x, p.y));
  };
  const onUp = () => {
    drag.current = null;
  };

  const search = () => {
    const img = imgRef.current;
    if (!img || !img.naturalWidth) return;
    try {
      const { sx, sy, sw, sh } = sourceRect(rect, img.naturalWidth, img.naturalHeight);
      const { w, h } = outputSize(sw, sh);
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("no canvas");
      ctx.drawImage(img, sx, sy, sw, sh, 0, 0, w, h);
      canvas.toBlob(
        (b) => (b ? onSearch(new File([b], "region.jpg", { type: "image/jpeg" })) : setError("Could not crop this photo.")),
        "image/jpeg",
        0.92,
      );
    } catch {
      setError("Could not crop this photo.");
    }
  };

  // stop touches reaching the lightbox, whose swipe handlers would change photo mid-drag
  const swallow = (e: React.TouchEvent) => e.stopPropagation();
  const pct = (v: number) => `${v * 100}%`;
  const at: Record<Corner, [number, number]> = {
    nw: [rect.x, rect.y],
    ne: [rect.x + rect.w, rect.y],
    sw: [rect.x, rect.y + rect.h],
    se: [rect.x + rect.w, rect.y + rect.h],
  };
  return (
    <>
      {box && (
        <div
          ref={layer}
          className="crop-layer"
          style={box}
          onPointerDown={onDown}
          onPointerMove={onMove}
          onPointerUp={onUp}
          onPointerCancel={onUp}
          onTouchStart={swallow}
          onTouchMove={swallow}
          onTouchEnd={swallow}
        >
          {/* the dimming is clipped to the photo; the handles are not, so one at the edge stays grabbable */}
          <div className="crop-dim">
            <div
              className="crop-box"
              data-kind="move"
              style={{ left: pct(rect.x), top: pct(rect.y), width: pct(rect.w), height: pct(rect.h) }}
            />
          </div>
          {CORNERS.map((c) => (
            <div key={c} className="crop-handle" data-kind={c} style={{ left: pct(at[c][0]), top: pct(at[c][1]) }} />
          ))}
        </div>
      )}
      <div className="crop-bar">
        {error ? <span className="crop-error">{error}</span> : <span className="crop-hint">Drag the box over what you want to find</span>}
        <button onClick={onCancel}>Cancel</button>
        <button className="primary" onClick={search} disabled={!box}>
          Search this region
        </button>
      </div>
    </>
  );
}
