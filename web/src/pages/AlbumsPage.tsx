import { useEffect, useState } from "react";

import { api, type Album, type Group, type Story } from "../api";
import { Lightbox } from "../components/Lightbox";
import { PhotoGrid } from "../components/PhotoGrid";
import { LabelBest } from "./LabelBest";
import { TrashList } from "./TrashList";
import { formatDate } from "../format";
import { navigate, type Route } from "../router";
import { startRegionSearch } from "../regionSearch";

export function AlbumsPage({ route }: { route: Route }) {
  return route.path[1] ? <AlbumDetail id={route.path[1]} /> : <AlbumList />;
}

function AlbumList() {
  const [albums, setAlbums] = useState<Album[] | null>(null);
  useEffect(() => void api.albums().then(setAlbums).catch(() => setAlbums([])), []);
  return (
    <div className="page">
      <header className="page-header">
        <h1>Albums</h1>
      </header>
      {albums === null && <div className="spinner" />}
      {albums?.length === 0 && <div className="empty">No albums yet. Run <code>photo-search organize</code>.</div>}
      <div className="album-grid">
        {albums?.map((a) => (
          <button key={a.id} className="album" onClick={() => navigate(`albums/${a.id}`)}>
            {a.cover_url && <img src={a.cover_url} loading="lazy" alt="" />}
            <div className="album-text">
              <b>{a.title}</b>
              <span className="muted small">
                {formatDate(a.start_at)}
                {a.end_at && formatDate(a.end_at) !== formatDate(a.start_at) ? ` – ${formatDate(a.end_at)}` : ""} · {a.n_photos}
              </span>
              {a.summary && <span className="small">{a.summary}</span>}
            </div>
          </button>
        ))}
      </div>
    </div>
  );
}

function AlbumDetail({ id }: { id: string }) {
  const [album, setAlbum] = useState<Awaited<ReturnType<typeof api.album>> | null>(null);
  const [open, setOpen] = useState<number | null>(null);
  useEffect(() => void api.album(id).then(setAlbum), [id]);
  const photos = (album?.photos ?? []).map((p) => ({ photo_id: p.id, thumb_url: p.thumb_url, is_video_frame: p.is_video_frame }));
  return (
    <div className="page">
      <header className="page-header">
        <button className="ghost" onClick={() => navigate("albums")}>
          ‹ Albums
        </button>
        <h1>{album?.title ?? "…"}</h1>
      </header>
      {album?.summary && <p className="muted">{album.summary}</p>}
      {album && (
        <TripStory
          id={id}
          initial={album.story}
          thumbs={new Map(album.photos.map((p, i) => [p.id, { url: p.thumb_url, index: i }]))}
          onOpen={setOpen}
        />
      )}
      <PhotoGrid photos={photos} onOpen={setOpen} loading={album === null} />
      {open !== null && <Lightbox items={photos} index={open} onIndex={setOpen} onClose={() => setOpen(null)} onRegionSearch={startRegionSearch} />}
    </div>
  );
}

function TripStory({ id, initial, thumbs, onOpen }: {
  id: string;
  initial: Story | null;
  thumbs: Map<string, { url: string; index: number }>;
  onOpen: (index: number) => void;
}) {
  const [story, setStory] = useState(initial);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const write = async () => {
    setBusy(true);
    setError(null);
    try {
      setStory(await api.writeStory(id));
    } catch (e) {
      setError(e instanceof Error ? e.message : "could not write the story");
    }
    setBusy(false);
  };
  return (
    <section className="story">
      {story?.paragraphs.map((p, i) => (
        <div key={i}>
          <p>{p.text}</p>
          <div className="story-photos">
            {p.photo_ids.map((pid) => {
              const t = thumbs.get(pid); // a cited photo may have been trashed since
              return t ? (
                <button key={pid} onClick={() => onOpen(t.index)} aria-label="open photo">
                  <img src={t.url} loading="lazy" alt="" />
                </button>
              ) : null;
            })}
          </div>
        </div>
      ))}
      {error && <div className="notice error">{error}</div>}
      <button className="link" disabled={busy} onClick={() => void write()}>
        {busy ? "Writing…" : story ? "Rewrite story" : "Write a story"}
      </button>
    </section>
  );
}

export function OrganizePage({ route }: { route: Route }) {
  const k = route.params.get("kind");
  const kind = k === "burst" || k === "label" || k === "trash" ? k : "duplicate";
  return (
    <div className="page">
      <header className="page-header">
        <h1>Organize</h1>
        <div className="tabs">
          <button className={kind === "duplicate" ? "active" : ""} onClick={() => navigate("organize", { kind: "duplicate" })}>
            Duplicates
          </button>
          <button className={kind === "burst" ? "active" : ""} onClick={() => navigate("organize", { kind: "burst" })}>
            Bursts
          </button>
          <button className={kind === "label" ? "active" : ""} onClick={() => navigate("organize", { kind: "label" })}>
            Label best shots
          </button>
          <button className={kind === "trash" ? "active" : ""} onClick={() => navigate("organize", { kind: "trash" })}>
            Trash
          </button>
        </div>
      </header>
      {kind === "label" ? <LabelBest /> : kind === "trash" ? <TrashList /> : <GroupList kind={kind} />}
    </div>
  );
}

function GroupList({ kind }: { kind: "duplicate" | "burst" }) {
  const [groups, setGroups] = useState<Group[] | null>(null);
  const [open, setOpen] = useState<{ g: number; i: number } | null>(null);
  const [keeper, setKeeper] = useState<Record<number, string>>({}); // user's override of the suggested ★
  const [picking, setPicking] = useState<number | null>(null);
  const [busy, setBusy] = useState<number | null>(null);
  const [notice, setNotice] = useState<{ text: string; undo?: string[]; error?: boolean } | null>(null);
  useEffect(() => {
    setGroups(null);
    setKeeper({});
    setPicking(null);
    setNotice(null);
    void api.groups(kind).then(setGroups).catch(() => setGroups([]));
  }, [kind]);

  const keepOne = async (g: Group) => {
    const keep = keeper[g.group_id] ?? g.photos.find((p) => p.is_best)?.photo_id ?? g.photos[0].photo_id;
    const others = g.photos.length - 1;
    if (!window.confirm(`Keep the selected photo and move the other ${others} to the trash? You can restore them from the Trash tab.`)) return;
    setBusy(g.group_id);
    try {
      const r = await api.keepOne(kind, g.group_id, keep, g.photos.map((p) => p.photo_id));
      setGroups((gs) => (gs ?? []).filter((x) => x.group_id !== g.group_id));
      const bad = r.failed.length;
      // some stayed behind: show the group as it is now
      if (bad) void api.groups(kind).then(setGroups).catch(() => undefined);
      setNotice({
        text: `Moved ${r.trashed.length} to the trash${bad ? `; ${bad} could not be moved (${r.failed[0].error})` : ""}.`,
        undo: r.trash_ids.length ? r.trash_ids : undefined,
        error: bad > 0,
      });
    } catch (e) {
      setNotice({ text: e instanceof Error ? e.message : "could not trash", error: true });
    } finally {
      setBusy(null);
    }
  };

  const undo = async () => {
    if (!notice?.undo) return;
    const r = await api.restoreTrash(notice.undo).catch((e: Error) => {
      setNotice({ ...notice, text: `Could not undo: ${e.message}`, error: true });
      return null;
    });
    if (!r) return;
    setNotice({
      text: `Restored ${r.restored} photo${r.restored === 1 ? "" : "s"}. They reappear in groups after you run photo-search organize.`,
      error: r.failed.length > 0,
    });
  };

  return (
    <>
      <p className="muted small">
        {kind === "duplicate"
          ? "Near-identical copies (same content by CLIP and by perceptual hash). ★ marks the one to keep: the RAW if there is one, then most pixels, then sharpest."
          : "Frames shot within a couple of seconds that look alike. ★ marks the sharpest."}{" "}
        Nothing is deleted: the rest go to the Trash tab.
      </p>
      {notice && (
        <div className={`notice${notice.error ? " error" : ""}`}>
          {notice.text}
          {notice.undo && <button className="link" onClick={() => void undo()}>Undo</button>}
        </div>
      )}
      {groups === null && <div className="spinner" />}
      {groups?.length === 0 && <div className="empty">Nothing found. Run <code>photo-search organize</code>.</div>}
      {groups?.map((g, gi) => {
        const keepId = keeper[g.group_id] ?? g.photos.find((p) => p.is_best)?.photo_id;
        const isPicking = picking === g.group_id;
        return (
          <div key={g.group_id} className="group">
            <div className="group-head">
              <span className="muted small">{g.size} photos · {formatDate(g.photos[0]?.taken_at, true)}</span>
              <span className="group-actions">
                <button className="link" onClick={() => setPicking(isPicking ? null : g.group_id)}>
                  {isPicking ? "Done choosing" : "Change keeper"}
                </button>
                <button className="primary" disabled={busy === g.group_id} onClick={() => void keepOne(g)}>
                  Keep ★, trash {g.size - 1}
                </button>
              </span>
            </div>
            {isPicking && <div className="muted small">Tap the photo you want to keep.</div>}
            <PhotoGrid
              photos={g.photos.map((p) => ({ photo_id: p.photo_id, thumb_url: p.thumb_url, badge: p.photo_id === keepId ? "★ keep" : undefined }))}
              onOpen={(i) => {
                if (isPicking) setKeeper((k) => ({ ...k, [g.group_id]: g.photos[i].photo_id }));
                else setOpen({ g: gi, i });
              }}
            />
          </div>
        );
      })}
      {open && groups && (
        <Lightbox
          items={groups[open.g].photos}
          index={open.i}
          onIndex={(i) => setOpen({ g: open.g, i })}
          onClose={() => setOpen(null)}
        />
      )}
    </>
  );
}
