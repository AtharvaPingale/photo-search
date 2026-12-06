import { useCallback, useEffect, useRef, useState } from "react";

import { api, type QualityGroup, type QualityStats } from "../api";

// One burst at a time: tap the best shot. Labels train the best-shot model (see workers/quality.py),
// so the point is to judge the way you would if you were keeping one: focus on the subject, exposure,
// expression, not just overall sharpness.
export function LabelBest() {
  const [queue, setQueue] = useState<QualityGroup[] | null>(null);
  const [stats, setStats] = useState<QualityStats | null>(null);
  const [zoom, setZoom] = useState(false);
  const [last, setLast] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const seen = useRef(new Set<number>()); // skipped this session; they'd otherwise come straight back
  const busy = useRef(false);

  const refill = useCallback(async () => {
    const more = await api.qualityNext(8);
    setQueue((q) => {
      const have = new Set((q ?? []).map((g) => g.group_id));
      return [...(q ?? []), ...more.filter((g) => !have.has(g.group_id) && !seen.current.has(g.group_id))];
    });
  }, []);
  const refreshStats = useCallback(() => void api.qualityStats().then(setStats).catch(() => undefined), []);

  useEffect(() => {
    void refill().catch(() => setQueue([]));
    refreshStats();
  }, [refill, refreshStats]);

  const current = queue?.[0];
  const advance = () => {
    setQueue((q) => (q ?? []).slice(1));
    if ((queue?.length ?? 0) <= 3) void refill().catch(() => undefined);
  };

  const choose = async (best: string) => {
    if (!current || busy.current) return;
    busy.current = true;
    setError(null);
    try {
      const r = await api.qualityLabel(best, current.photos.map((p) => p.photo_id));
      setLast(r.label_set);
      seen.current.add(current.group_id);
      advance();
      refreshStats();
    } catch (e) {
      setError(e instanceof Error ? e.message : "could not save the label");
    } finally {
      busy.current = false;
    }
  };

  const skip = () => {
    if (!current) return;
    seen.current.add(current.group_id);
    advance();
  };

  const undo = async () => {
    if (!last) return;
    await api.qualityUndo(last);
    setLast(null);
    seen.current.clear();
    setQueue([]);
    await refill();
    refreshStats();
  };

  return (
    <div className="label-best">
      <p className="muted small">
        Tap the best shot in each burst. Skip if you can't tell.{" "}
        {stats && (
          <>
            <b>{stats.labelled_sets}</b> labelled
            {stats.labelled_sets < stats.needed
              ? `, ${stats.needed - stats.labelled_sets} more before the model can train.`
              : ". Enough to train: "}
            {stats.labelled_sets >= stats.needed && <code>photo-search quality train</code>}
            {stats.head && (
              <>
                {" "}Current model: {Math.round(stats.head.cv_top1 * 100)}% held-out top-1 on {stats.head.n_sets} groups.
              </>
            )}
          </>
        )}
      </p>
      {error && <div className="error">{error}</div>}
      {queue === null && <div className="spinner" />}
      {queue && !current && (
        <div className="empty">No unlabelled bursts left. Run <code>photo-search organize</code> to find more.</div>
      )}
      {current && (
        <>
          <div className={`label-grid n${Math.min(current.photos.length, 4)}`}>
            {current.photos.map((p) => (
              <button key={p.photo_id} className="label-tile" onClick={() => void choose(p.photo_id)} aria-label="this is the best shot">
                <img src={zoom ? p.display_url : p.thumb_url} alt="" draggable={false} />
              </button>
            ))}
          </div>
          <div className="label-actions">
            <button onClick={skip}>Skip</button>
            <button onClick={() => setZoom((z) => !z)}>{zoom ? "Smaller" : "Full size (to judge focus)"}</button>
            <button onClick={() => void undo()} disabled={!last}>Undo last</button>
          </div>
        </>
      )}
    </div>
  );
}
