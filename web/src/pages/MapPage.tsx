import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { useCallback, useEffect, useRef, useState, type FormEvent } from "react";

import { api, type Hit, type MapCluster, type MapInfo } from "../api";
import { addBasemap } from "../basemap";
import { Lightbox } from "../components/Lightbox";
import { PhotoGrid } from "../components/PhotoGrid";
import { useInfinite } from "../hooks/useInfinite";
import { formatBBox, nearestLon, parseView, viewBBox, type BBox } from "../mapGeo";
import { startRegionSearch } from "../regionSearch";
import { navigate, type Route } from "../router";

const PAGE = 60;
const MAX_ZOOM = 18;

function pin(c: MapCluster): L.DivIcon {
  const el = document.createElement("div");
  const img = document.createElement("img");
  img.src = c.thumb_url;
  img.alt = "";
  el.append(img);
  if (c.n > 1) {
    const n = document.createElement("span");
    n.textContent = c.n > 999 ? `${Math.floor(c.n / 1000)}k` : String(c.n);
    el.append(n);
  }
  return L.divIcon({ html: el, className: "map-pin", iconSize: [52, 52] });
}

const currentBBox = (map: L.Map): BBox => {
  const b = map.getBounds();
  return viewBBox(b.getWest(), b.getSouth(), b.getEast(), b.getNorth());
};

export default function MapPage({ route }: { route: Route }) {
  const [info, setInfo] = useState<MapInfo | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [picked, setPicked] = useState<MapCluster | null>(null);
  const [text, setText] = useState("");
  const box = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const initialView = useRef(parseView(route.params.get("at")));

  useEffect(() => {
    api.mapInfo().then(setInfo).catch((e: Error) => setError(e.message));
  }, []);

  useEffect(() => {
    if (!info?.bounds || !box.current) return;
    const map = L.map(box.current, { worldCopyJump: true, minZoom: 1, maxZoom: MAX_ZOOM });
    mapRef.current = map;
    const view = initialView.current;
    const b = info.bounds;
    if (view) map.setView([view.lat, view.lon], view.zoom);
    else map.fitBounds([[b.south, b.west], [b.north, b.east]], { padding: [40, 40], maxZoom: 12 });
    addBasemap(map, info.basemap).catch(() => setError("Couldn't load the map background."));

    const pins = L.layerGroup().addTo(map);
    let latest = 0;
    let alive = true;
    const refresh = async () => {
      const seq = ++latest;
      const { lat, lng } = map.getCenter();
      // not navigate(): that would re-render the page on every pan
      window.history.replaceState(null, "", `#/map?at=${lat.toFixed(5)},${lng.toFixed(5)},${map.getZoom()}`);
      try {
        const clusters = await api.mapClusters(currentBBox(map), Math.round(map.getZoom()));
        if (!alive || seq !== latest) return; // a later pan already replaced this view
        pins.clearLayers();
        for (const c of clusters) {
          const label = `${c.n} ${c.n === 1 ? "photo" : "photos"}${c.place_name ? ` · ${c.place_name}` : ""}`;
          L.marker([c.lat, nearestLon(c.lon, lng)], { icon: pin(c), title: label })
            .on("click", () => setPicked(c))
            .addTo(pins);
        }
        setError(null);
      } catch (e) {
        if (alive && seq === latest) setError((e as Error).message);
      }
    };
    map.on("moveend", refresh);
    void refresh();
    return () => {
      alive = false;
      mapRef.current = null;
      map.remove();
    };
  }, [info]);

  const search = (e: FormEvent) => {
    e.preventDefault();
    if (mapRef.current) navigate("search", { ...(text.trim() ? { q: text.trim() } : {}), bbox: formatBBox(currentBBox(mapRef.current)) });
  };

  const zoomTo = (c: MapCluster) => {
    setPicked(null);
    const east = nearestLon(c.east, c.west);
    mapRef.current?.fitBounds([[c.south, c.west], [c.north, east]], { padding: [60, 60], maxZoom: MAX_ZOOM });
  };

  return (
    <div className="page">
      {error && <div className="banner warn">{error}</div>}
      {info && !info.bounds && <div className="empty">None of your photos have a GPS location yet.</div>}
      {info?.bounds && (
        <>
          <form className="map-search" onSubmit={search}>
            <input value={text} onChange={(e) => setText(e.target.value)} placeholder="Search what's in this area…" aria-label="search this area" />
            <button className="primary">Search area</button>
          </form>
          <div className="map" ref={box} />
          <div className="muted small summary">
            {info.located.toLocaleString()} on the map
            {info.unlocated > 0 && ` · ${info.unlocated.toLocaleString()} without a location`}
          </div>
        </>
      )}
      {picked && <ClusterPhotos key={picked.photo_id + picked.n} cluster={picked} onZoom={() => zoomTo(picked)} onClose={() => setPicked(null)} />}
    </div>
  );
}

function ClusterPhotos({ cluster, onZoom, onClose }: { cluster: MapCluster; onZoom: () => void; onClose: () => void }) {
  const [open, setOpen] = useState<number | null>(null);
  const head = useRef<HTMLDivElement>(null);
  const fetchPage = useCallback(
    async (offset: number): Promise<Hit[]> => {
      const { west, south, east, north } = cluster;
      const rows = await api.browse({ bbox: { west, south, east, north }, media: "photo" }, PAGE, offset);
      return rows.map((r) => ({ ...(r as unknown as Hit), photo_id: r.id }));
    },
    [cluster],
  );
  const { items, loading, error, sentinel } = useInfinite<Hit>(`${cluster.photo_id}:${cluster.n}`, fetchPage, PAGE);
  // braces matter: newer browsers return a Promise here, which React would call as a cleanup
  useEffect(() => {
    head.current?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  return (
    <section>
      <div className="page-header map-picked" ref={head}>
        <h2>
          {cluster.n.toLocaleString()} {cluster.n === 1 ? "photo" : "photos"}
          {cluster.place_name && ` · ${cluster.place_name}`}
        </h2>
        <div className="actions">
          <button className="ghost" onClick={onZoom}>Zoom in</button>
          <button className="ghost" onClick={onClose}>Close</button>
        </div>
      </div>
      {error && <div className="banner warn">{error}</div>}
      <PhotoGrid photos={items} onOpen={setOpen} sentinel={sentinel} loading={loading} />
      {open !== null && (
        <Lightbox
          items={items}
          index={open}
          onIndex={setOpen}
          onClose={() => setOpen(null)}
          onRegionSearch={startRegionSearch}
          onSimilar={(id) => navigate("search", { like: id })}
        />
      )}
    </section>
  );
}
