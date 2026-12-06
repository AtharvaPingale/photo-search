import { describe, expect, it } from "vitest";

import { initialRect, MIN, moveRect, outputSize, resizeRect, sourceRect, toNorm } from "./crop";

const box = { left: 100, top: 50, width: 400, height: 200 };

describe("toNorm", () => {
  it("maps client pixels to fractions of the image box", () => {
    expect(toNorm(300, 150, box)).toEqual({ x: 0.5, y: 0.5 });
    expect(toNorm(100, 50, box)).toEqual({ x: 0, y: 0 });
  });
  it("clamps pointers that leave the image", () => {
    expect(toNorm(-999, 9999, box)).toEqual({ x: 0, y: 1 });
    expect(toNorm(9999, -999, box)).toEqual({ x: 1, y: 0 });
  });
  it("survives a box that hasn't been laid out yet", () => {
    expect(toNorm(10, 10, { left: 0, top: 0, width: 0, height: 0 })).toEqual({ x: 0, y: 0 });
  });
});

describe("moveRect", () => {
  it("moves the box", () => {
    const r = moveRect({ x: 0.2, y: 0.2, w: 0.4, h: 0.4 }, 0.1, -0.05);
    expect(r.x).toBeCloseTo(0.3);
    expect(r.y).toBeCloseTo(0.15);
  });
  it("stops at every edge without changing size", () => {
    const r = { x: 0.2, y: 0.2, w: 0.4, h: 0.4 };
    expect(moveRect(r, -5, -5)).toEqual({ x: 0, y: 0, w: 0.4, h: 0.4 });
    const far = moveRect(r, 5, 5);
    expect(far.x + far.w).toBeCloseTo(1);
    expect(far.y + far.h).toBeCloseTo(1);
    expect(far.w).toBe(0.4);
  });
});

describe("resizeRect", () => {
  const r = { x: 0.2, y: 0.3, w: 0.4, h: 0.4 }; // spans x 0.2..0.6, y 0.3..0.7
  it("moves only the dragged corner", () => {
    const se = resizeRect(r, "se", 0.8, 0.9);
    expect(se).toEqual({ x: 0.2, y: 0.3, w: expect.closeTo(0.6), h: expect.closeTo(0.6) });
    const nw = resizeRect(r, "nw", 0.1, 0.1);
    expect(nw.x).toBe(0.1);
    expect(nw.y).toBe(0.1);
    expect(nw.x + nw.w).toBeCloseTo(0.6); // the opposite corner did not move
    expect(nw.y + nw.h).toBeCloseTo(0.7);
  });
  it("handles the other two corners", () => {
    const ne = resizeRect(r, "ne", 0.9, 0.1);
    expect([ne.x, ne.y]).toEqual([0.2, 0.1]);
    expect(ne.x + ne.w).toBeCloseTo(0.9);
    const sw = resizeRect(r, "sw", 0.05, 0.95);
    expect([sw.x, sw.y]).toEqual([0.05, 0.3]);
    expect(sw.y + sw.h).toBeCloseTo(0.95);
  });
  it("cannot flip over or shrink below the minimum", () => {
    const crushed = resizeRect(r, "se", 0, 0);
    expect(crushed.w).toBeCloseTo(MIN);
    expect(crushed.h).toBeCloseTo(MIN);
    expect(crushed.x).toBe(0.2); // anchored corner untouched
    const flipped = resizeRect(r, "nw", 0.99, 0.99);
    expect(flipped.w).toBeCloseTo(MIN);
    expect(flipped.x + flipped.w).toBeCloseTo(0.6);
  });
  it("cannot leave the image", () => {
    const out = resizeRect(r, "se", 7, 7);
    expect(out.x + out.w).toBeCloseTo(1);
    expect(out.y + out.h).toBeCloseTo(1);
    const nw = resizeRect(r, "nw", -7, -7);
    expect([nw.x, nw.y]).toEqual([0, 0]);
  });
});

describe("sourceRect", () => {
  it("rounds to whole pixels inside the image", () => {
    expect(sourceRect({ x: 0.25, y: 0.5, w: 0.5, h: 0.25 }, 2000, 1000)).toEqual({ sx: 500, sy: 500, sw: 1000, sh: 250 });
  });
  it("never produces an empty or out-of-bounds rectangle", () => {
    const full = sourceRect({ x: 0, y: 0, w: 1, h: 1 }, 640, 480);
    expect(full).toEqual({ sx: 0, sy: 0, sw: 640, sh: 480 });
    const edge = sourceRect({ x: 0.999, y: 0.999, w: 0.5, h: 0.5 }, 100, 100);
    expect(edge.sx + edge.sw).toBeLessThanOrEqual(100);
    expect(edge.sy + edge.sh).toBeLessThanOrEqual(100);
    expect(edge.sw).toBeGreaterThanOrEqual(1);
    const tiny = sourceRect({ x: 0.5, y: 0.5, w: 0, h: 0 }, 100, 100);
    expect(tiny.sw).toBe(1);
    expect(tiny.sh).toBe(1);
  });
});

describe("outputSize", () => {
  it("scales the long side down to the cap, keeping the aspect ratio", () => {
    expect(outputSize(3000, 1500, 768)).toEqual({ w: 768, h: 384 });
    expect(outputSize(1500, 3000, 768)).toEqual({ w: 384, h: 768 });
  });
  it("never scales up", () => {
    expect(outputSize(200, 100, 768)).toEqual({ w: 200, h: 100 });
  });
  it("never rounds a side to zero", () => {
    expect(outputSize(5000, 2, 768).h).toBeGreaterThanOrEqual(1);
  });
});

describe("initialRect", () => {
  it("is a centred box well inside the image", () => {
    const r = initialRect();
    expect(r.x + r.w).toBeLessThan(1);
    expect(r.x).toBeGreaterThan(0);
    expect(r.w).toBeGreaterThan(MIN);
  });
});
