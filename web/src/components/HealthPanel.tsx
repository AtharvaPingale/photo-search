import { useEffect, useState } from "react";

import { api, type HealthReport } from "../api";
import { fmtAge, fmtBytes } from "../format";

const POLL_MS = 15_000;
const LABEL = { ok: "All good", warn: "Needs a look", problem: "Problem" } as const;

/** A section the server couldn't read arrives as { error }; show that instead of crashing on it. */
function readable<T extends object>(x: T | { error: string }): x is T {
  return !("error" in x);
}

export function HealthPanel() {
  const [rep, setRep] = useState<HealthReport | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let alive = true;
    const load = () => {
      if (document.hidden) return; // don't poll from a background tab
      api.health().then((r) => alive && (setRep(r), setFailed(false))).catch(() => alive && setFailed(true));
    };
    load();
    const t = setInterval(load, POLL_MS);
    document.addEventListener("visibilitychange", load);
    return () => {
      alive = false;
      clearInterval(t);
      document.removeEventListener("visibilitychange", load);
    };
  }, []);

  if (!rep) return failed ? <section className="card"><h3>Health</h3><p className="small error">Could not load the health report.</p></section> : <div className="spinner" />;
  const queued = rep.queue.available ? rep.queue.queues.reduce((n, q) => n + q.queued + q.running, 0) : 0;

  return (
    <section className="card health">
      <h3>
        Health <span className={`pill ${rep.status}`}>{LABEL[rep.status]}</span>
        {failed && <span className="muted small"> · connection lost, showing the last report</span>}
      </h3>

      {rep.alerts.length > 0 && (
        <ul className="alerts">
          {rep.alerts.map((a) => (
            <li key={a.key} className={a.level}>
              {a.message}
            </li>
          ))}
        </ul>
      )}

      <h4>Indexing</h4>
      {!readable(rep.stages) ? (
        <p className="small error">{rep.stages.error}</p>
      ) : (
        rep.stages.map((s) => (
          <div key={s.key} className={`stage${s.enabled ? "" : " off"}`}>
            <div className="stage-head">
              <span>{s.label}</span>
              <span className="muted small">
                {!s.enabled
                  ? "off"
                  : s.pending === 0
                    ? `${s.total.toLocaleString()} done`
                    : `${s.done.toLocaleString()} / ${s.total.toLocaleString()} · ${s.pending.toLocaleString()} left`}
              </span>
            </div>
            {s.enabled && (
              <div className="bar" role="progressbar" aria-valuenow={s.pct} aria-valuemin={0} aria-valuemax={100} aria-label={s.label}>
                <div className={s.pending === 0 ? "full" : ""} style={{ width: `${s.pct}%` }} />
              </div>
            )}
          </div>
        ))
      )}
      {readable(rep.errors) && rep.errors.count > 0 && (
        <details className="small">
          <summary>{rep.errors.count.toLocaleString()} {rep.errors.count === 1 ? 'photo' : 'photos'} couldn't be read</summary>
          <ul>
            {rep.errors.top.map((e) => (
              <li key={e.error}>
                {e.n.toLocaleString()} × <code>{e.error}</code>
              </li>
            ))}
          </ul>
        </details>
      )}

      <h4>Job queue</h4>
      {!rep.queue.available ? (
        <p className="small muted">Not reachable. Normal if you index with <code>photo-search index</code>; the watcher and workers need it.</p>
      ) : (
        <table className="small queue">
          <thead>
            <tr><th></th><th>waiting</th><th>running</th><th>failed</th><th>workers</th></tr>
          </thead>
          <tbody>
            {rep.queue.queues.map((q) => (
              <tr key={q.name} className={q.queued && !q.workers ? "bad" : ""}>
                <th>{q.name}</th>
                <td>{q.queued}</td>
                <td>{q.running}</td>
                <td className={q.failed ? "warnText" : ""}>{q.failed}</td>
                <td>{q.workers}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {rep.queue.available && queued === 0 && <p className="small muted">Nothing queued.</p>}

      <h4>Storage</h4>
      {readable(rep.disk) && (
        <>
          <div className="stage-head">
            <span>Data disk</span>
            <span className="muted small">{fmtBytes(rep.disk.free)} free of {fmtBytes(rep.disk.total)}</span>
          </div>
          <div className="bar"><div className={rep.disk.free_pct < 10 ? "low" : ""} style={{ width: `${100 - rep.disk.free_pct}%` }} /></div>
        </>
      )}
      {readable(rep.data) && (
        <p className="small">
          <span className="muted">Data folder </span>
          {rep.data.computing && Object.keys(rep.data.dirs).length === 0 ? (
            "measuring…"
          ) : (
            <>
              {fmtBytes(rep.data.total)}
              <span className="muted">
                {" "}({Object.entries(rep.data.dirs).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([k, v]) => `${k} ${fmtBytes(v)}`).join(", ")})
              </span>
            </>
          )}
        </p>
      )}
      {readable(rep.database) && (
        <p className="small">
          <span className="muted">Database </span>
          {fmtBytes(rep.database.bytes)}
          <span className="muted"> ({rep.database.tables.slice(0, 3).map((t) => `${t.name} ${fmtBytes(t.bytes)}`).join(", ")})</span>
        </p>
      )}

      <h4>Backups</h4>
      {!readable(rep.backups) ? (
        <p className="small error">{rep.backups.error}</p>
      ) : rep.backups.newest ? (
        <p className="small">
          Latest <b>{fmtAge(rep.backups.newest.age_hours)} ago</b> · {fmtBytes(rep.backups.newest.mb * 1e6)} · {rep.backups.count} kept ({fmtBytes(rep.backups.total_mb * 1e6)})
        </p>
      ) : (
        <p className="small warnText">None found in <code>{rep.backups.dir}</code>.</p>
      )}
    </section>
  );
}
