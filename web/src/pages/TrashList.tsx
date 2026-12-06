import { useCallback, useEffect, useState } from "react";

import { api, type TrashItem } from "../api";
import { PhotoGrid } from "../components/PhotoGrid";
import { formatDate } from "../format";

const REASON = { duplicate: "duplicate", burst: "burst", manual: "removed" } as const;

export function TrashList() {
  const [data, setData] = useState<{ items: TrashItem[]; total: number; bytes: number } | null>(null);
  const [selected, setSelected] = useState<Set<string>>(new Set());
  const [msg, setMsg] = useState<{ text: string; error?: boolean } | null>(null);
  const load = useCallback(() => void api.trash().then(setData).catch(() => setData({ items: [], total: 0, bytes: 0 })), []);
  useEffect(load, [load]);

  const toggle = (id: string) =>
    setSelected((s) => {
      const n = new Set(s);
      if (n.has(id)) n.delete(id);
      else n.add(id);
      return n;
    });

  const restore = async () => {
    const r = await api.restoreTrash([...selected]).catch((e: Error) => {
      setMsg({ text: `Could not restore: ${e.message}`, error: true });
      return null;
    });
    if (!r) return;
    setSelected(new Set());
    setMsg({
      text:
        `Restored ${r.restored}.` +
        (r.failed.length ? ` ${r.failed.length} could not be restored: ${r.failed[0].error}.` : "") +
        (r.restored && !r.queued && r.indexed ? " Run photo-search index to make them searchable again." : ""),
      error: r.failed.length > 0,
    });
    load();
  };

  return (
    <>
      <p className="muted small">
        Photos you removed from groups. Files are kept here, outside your library, until you purge them from the
        terminal: <code>photo-search trash purge</code> (older than 30 days) or <code>--all</code>.
        {data && data.total > 0 && <> {data.total} photos, {(data.bytes / 1e6).toFixed(0)} MB.</>}
      </p>
      {msg && <div className={`notice${msg.error ? " error" : ""}`}>{msg.text}</div>}
      {data === null && <div className="spinner" />}
      {data?.items.length === 0 && <div className="empty">The trash is empty.</div>}
      {data && data.items.length > 0 && (
        <>
          <div className="group-actions">
            <button className="primary" disabled={selected.size === 0} onClick={() => void restore()}>
              Restore {selected.size || ""} selected
            </button>
            <button className="link" onClick={() => setSelected(new Set(data.items.map((i) => i.id)))}>Select all</button>
            {selected.size > 0 && <button className="link" onClick={() => setSelected(new Set())}>Clear</button>}
          </div>
          <PhotoGrid
            photos={data.items.map((i) => ({
              photo_id: i.id,
              thumb_url: i.thumb_url ?? "",
              badge: `${REASON[i.reason]} · ${formatDate(i.trashed_at, true)}`,
            }))}
            selected={selected}
            onOpen={(idx) => toggle(data.items[idx].id)}
          />
        </>
      )}
    </>
  );
}
