import { describe, expect, it } from "vitest";

import { formatBBox, nearestLon, parseBBox, parseView, unwrapRing, viewBBox, wrapLon } from "./mapGeo";

describe("map geometry", () => {
  it("wraps longitudes only when they are out of range", () => {
    expect([wrapLon(180), wrapLon(-180), wrapLon(190), wrapLon(-190), wrapLon(725)]).toEqual([180, -180, -170, 170, 5]);
  });

  it("reports the whole world when zoomed all the way out", () => {
    expect(viewBBox(-300, -95, 300, 95)).toEqual({ west: -180, south: -90, east: 180, north: 90 });
  });

  it("marks a view over the antimeridian with west > east", () => {
    expect(viewBBox(170, -20, 190, 0)).toEqual({ west: 170, south: -20, east: -170, north: 0 });
  });

  it("moves a pin to the copy of the world in view", () => {
    expect(nearestLon(-179, 178)).toBe(181);
    expect(nearestLon(2, 365)).toBe(362);
    expect(nearestLon(2, 10)).toBe(2);
  });

  it("round-trips an area through the address and rejects junk", () => {
    const b = { west: 170, south: -20.5, east: -170, north: 0 };
    expect(parseBBox(formatBBox(b))).toEqual(b);
    for (const bad of [null, "", "1,2,3", "a,b,c,d", "0,10,1,5", "-200,0,1,1"]) expect(parseBBox(bad)).toBeNull();
    expect(parseView("48.8,2.3,12")).toEqual({ lat: 48.8, lon: 2.3, zoom: 12 });
    expect(parseView("100,2,3")).toBeNull();
  });

  it("keeps outline rings continuous", () => {
    expect(unwrapRing([[179, 0], [-179, 0], [-178, 1], [179, 0]]).map((p) => p[0])).toEqual([179, 181, 182, 179]);
  });
});
