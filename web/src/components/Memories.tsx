import { useEffect, useState } from "react";

import { api, type Memories as MemoriesData, type MemoryYear } from "../api";
import { formatDate } from "../format";
import { navigate } from "../router";
import { Lightbox } from "./Lightbox";
import { startRegionSearch } from "../regionSearch";

const SHOWN = 3;

/** The viewer's own calendar date. Photo times are camera wall-clock, so "today" must be local. */
function localToday(): string {
  const d = new Date();
  const p = (n: number) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function ago(n: number): string {
  return n === 1 ? "1 year ago" : `${n} years ago`;
}

// "On this day": a strip per past year, plus trips that started around now in earlier years.
// Renders nothing when there is nothing to show, so a new library just looks like the Recent grid.
export function Memories() {
  const [data, setData] = useState<MemoriesData | null>(null);
  const [all, setAll] = useState(false);
  const [open, setOpen] = useState<{ year: MemoryYear; i: number } | null>(null);
  useEffect(() => {
    void api.memories(localToday()).then(setData).catch(() => setData(null));
  }, []);
  if (!data || (data.years.length === 0 && data.trips.length === 0)) return null;
  const years = all ? data.years : data.years.slice(0, SHOWN);
  return (
    <section className="memories">
      <h2 className="section-title">On this day</h2>
      {data.trips.length > 0 && (
        <div className="memory-trips">
          {data.trips.map((t) => (
            <button key={t.album_id} className="memory-trip" onClick={() => navigate(`albums/${t.album_id}`)}>
              {t.cover_url && <img src={t.cover_url} loading="lazy" alt="" />}
              <span>
                <b>{t.title}</b>
                <span className="muted small">
                  {ago(t.years_ago)} · {formatDate(t.start_at)} · {t.n_photos} photos
                </span>
              </span>
            </button>
          ))}
        </div>
      )}
      {years.map((y) => (
        <div key={y.year} className="memory-year">
          <div className="memory-head">
            <b>{ago(y.years_ago)}</b>
            <span className="muted small">
              {y.year}
              {y.places.length > 0 && ` · ${y.places.join(", ")}`} · {y.n_photos} photos
            </span>
          </div>
          <div className="memory-row">
            {y.photos.map((p, i) => (
              <button key={p.photo_id} onClick={() => setOpen({ year: y, i })} aria-label={`photo from ${y.year}`}>
                <img src={p.thumb_url} loading="lazy" decoding="async" alt="" draggable={false} />
              </button>
            ))}
          </div>
        </div>
      ))}
      {!all && data.years.length > SHOWN && (
        <button className="link" onClick={() => setAll(true)}>
          Show {data.years.length - SHOWN} more {data.years.length - SHOWN === 1 ? "year" : "years"}
        </button>
      )}
      {open && (
        <Lightbox
          items={open.year.photos}
          index={open.i}
          onIndex={(i) => setOpen({ year: open.year, i })}
          onClose={() => setOpen(null)}
          onRegionSearch={startRegionSearch}
        />
      )}
    </section>
  );
}
