// The map background. Only "tiles" (set up on purpose with PS_MAP_TILE_URL) leaves this machine.
import type { FeatureCollection, MultiPolygon, Polygon } from "geojson";
import L from "leaflet";
import { feature } from "topojson-client";
import type { GeometryCollection, Topology } from "topojson-specification";

import type { MapInfo } from "./api";
import { unwrapRing } from "./mapGeo";

export async function addBasemap(map: L.Map, basemap: MapInfo["basemap"]): Promise<void> {
  if (basemap.kind === "tiles") {
    L.tileLayer(basemap.url, { attribution: basemap.attribution, maxZoom: 19 }).addTo(map);
    return;
  }
  if (basemap.kind === "pmtiles") {
    const [{ leafletLayer }, { PMTiles }] = await Promise.all([import("protomaps-leaflet"), import("pmtiles")]);
    const archive = new PMTiles(basemap.url);
    // The renderer assumes data up to zoom 15; a smaller extract would go blank when zoomed in
    // unless told where its detail stops.
    const { maxZoom } = await archive.getHeader();
    const light = window.matchMedia("(prefers-color-scheme: light)").matches;
    (leafletLayer({ url: archive, maxDataZoom: maxZoom, flavor: light ? "light" : "dark", lang: "en" }) as unknown as L.Layer).addTo(map);
    return;
  }
  const topo = (await import("world-atlas/countries-50m.json")).default as unknown as Topology;
  const countries = feature(topo, topo.objects.countries as GeometryCollection) as unknown as FeatureCollection<Polygon | MultiPolygon>;
  for (const f of countries.features) {
    const g = f.geometry;
    if (g.type === "Polygon") g.coordinates = g.coordinates.map(unwrapRing);
    else g.coordinates = g.coordinates.map((poly) => poly.map(unwrapRing));
  }
  // one copy either side, so panning across the date line doesn't run out of land
  for (const shift of [-360, 0, 360]) {
    L.geoJSON(countries, {
      interactive: false,
      coordsToLatLng: ([lon, lat]) => L.latLng(lat, lon + shift),
      style: { className: "land", weight: 1 },
      attribution: "Natural Earth",
    }).addTo(map);
  }
}
