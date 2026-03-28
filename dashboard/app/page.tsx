"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { kindAccent, kindLabel, formatTime } from "@/lib/eventMeta";

type LogFileColumn = {
  id: string;
  title: string;
  subtitle: string;
  relPath: string | null;
  tail: string;
  exists: boolean;
  bytes: number;
  note: string | null;
  source?: "file" | "docker";
};

type LogPayload = {
  events: Record<string, unknown>[];
  logFiles: LogFileColumn[];
  voicecodeRoot: string;
  logFileCount: number;
};

function summarizeEvent(ev: Record<string, unknown>): string {
  const k = String(ev.kind ?? "");
  const parts: string[] = [];
  if (ev.room) parts.push(`room=${ev.room}`);
  if (ev.job_id) parts.push(`job=${ev.job_id}`);
  if (ev.identity) parts.push(`id=${ev.identity}`);
  if (ev.local_identity) parts.push(`agent=${ev.local_identity}`);
  if (ev.remote_participants != null) parts.push(`remotes=${ev.remote_participants}`);
  if (ev.samples != null) parts.push(`samples=${ev.samples}`);
  if (ev.duration_s != null) parts.push(`dur=${ev.duration_s}s`);
  if (ev.lang) parts.push(`lang=${ev.lang}`);
  if (ev.language) parts.push(`lang=${ev.language}`);
  if (ev.text_preview) parts.push(`text=${String(ev.text_preview).slice(0, 120)}`);
  if (ev.text && k === "stt_final") parts.push(`"${String(ev.text).slice(0, 200)}${String(ev.text).length > 200 ? "…" : ""}"`);
  if (ev.role && k === "conversation_item") {
    parts.push(`role=${ev.role}`);
    if (ev.text) parts.push(`"${String(ev.text).slice(0, 280)}${String(ev.text).length > 280 ? "…" : ""}"`);
  }
  if (ev.old_state != null && ev.new_state != null) parts.push(`${ev.old_state} → ${ev.new_state}`);
  if (ev.model) parts.push(`model=${ev.model}`);
  if (ev.stream != null) parts.push(`stream=${ev.stream}`);
  if (ev.user_preview) parts.push(`user="${String(ev.user_preview).slice(0, 120)}…"`);
  if (ev.pcm_bytes != null) parts.push(`pcm=${ev.pcm_bytes}b`);
  if (ev.sample_rate) parts.push(`sr=${ev.sample_rate}`);
  if (ev.message) parts.push(String(ev.message));
  return parts.join(" · ") || JSON.stringify(ev);
}

function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1024 * 1024)).toFixed(1)} MB`;
}

/** Keeps each log column pinned to the latest lines when ``tail`` updates (polling). */
function LogColumnTail({
  tail,
  exists,
  className,
}: {
  tail: string;
  exists: boolean;
  className: string;
}) {
  const ref = useRef<HTMLPreElement>(null);
  const display = tail || (exists ? "(empty)" : "(file not created yet)");

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [display]);

  return (
    <pre ref={ref} className={className}>
      {display}
    </pre>
  );
}

export default function Home() {
  const [data, setData] = useState<LogPayload | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [paused, setPaused] = useState(false);

  const load = useCallback(async () => {
    try {
      const r = await fetch("/api/logs", { cache: "no-store" });
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      const j = (await r.json()) as LogPayload;
      setData(j);
      setErr(null);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  useEffect(() => {
    if (paused) return;
    const id = setInterval(load, 5000);
    return () => clearInterval(id);
  }, [load, paused]);

  return (
    <div className="min-h-screen bg-zinc-950 text-zinc-100">
      <header className="border-b border-zinc-800 px-6 py-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">Voicecode dashboard</h1>
          <p className="text-xs text-zinc-500 mt-0.5">
            {data?.logFileCount ?? "—"} log sources · timeline + one column per source (files under{" "}
            <code className="text-zinc-400">.logs/</code>, LiveKit via <code className="text-zinc-400">docker logs</code>)
          </p>
        </div>
        <div className="flex items-center gap-2 text-sm">
          <label className="flex items-center gap-2 cursor-pointer text-zinc-400">
            <input
              type="checkbox"
              checked={paused}
              onChange={(e) => setPaused(e.target.checked)}
              className="rounded border-zinc-600"
            />
            Pause refresh
          </label>
          <button
            type="button"
            onClick={() => load()}
            className="rounded-md bg-zinc-800 hover:bg-zinc-700 px-3 py-1.5 text-zinc-200"
          >
            Refresh
          </button>
        </div>
      </header>

      <main className="max-w-[1920px] mx-auto px-4 py-6 space-y-8">
        {err && (
          <div className="rounded-lg border border-red-900/80 bg-red-950/40 px-4 py-3 text-sm text-red-200">
            {err}
          </div>
        )}

        <section>
          <h2 className="text-sm font-medium text-zinc-400 mb-3">Event timeline</h2>
          <div className="space-y-2 max-h-[40vh] overflow-y-auto pr-1">
            {!data?.events?.length && (
              <p className="text-sm text-zinc-500">
                No structured events yet. Run the agent (<code className="text-zinc-400">main.py dev</code>) and speak — events append to{" "}
                <code className="text-zinc-400">.logs/voicecode_events.jsonl</code>.
              </p>
            )}
            {data?.events.map((ev, i) => {
              const kind = String(ev.kind ?? "unknown");
              return (
                <div
                  key={`${kind}-${i}-${ev.ts}`}
                  className={`rounded-md border border-zinc-800 bg-zinc-900/50 pl-3 border-l-4 ${kindAccent(kind)} py-2 px-3`}
                >
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <span className="text-xs font-mono text-zinc-500">{formatTime(ev.ts)}</span>
                    <span className="text-xs uppercase tracking-wide text-zinc-400">{kindLabel(kind)}</span>
                  </div>
                  <p className="text-sm text-zinc-200 mt-1 break-words">{summarizeEvent(ev)}</p>
                </div>
              );
            })}
          </div>
        </section>

        <section>
          <h2 className="text-sm font-medium text-zinc-400 mb-3">Log files (one column each)</h2>
          <div className="grid w-full grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 items-stretch">
            {data?.logFiles?.map((lf) => (
              <div
                key={lf.id}
                className="flex min-w-0 flex-col min-h-[280px] rounded-lg border border-zinc-800 bg-zinc-900/40 overflow-hidden"
              >
                <div className="px-3 py-2 border-b border-zinc-800 bg-zinc-900/80">
                  <h3 className="text-sm font-medium text-zinc-200">{lf.title}</h3>
                  <p className="text-[11px] text-zinc-500 mt-0.5 leading-snug">{lf.subtitle}</p>
                  {lf.relPath && (
                    <p className="text-[10px] font-mono text-zinc-600 mt-1 truncate" title={lf.relPath}>
                      {lf.relPath}
                    </p>
                  )}
                  <div className="flex flex-wrap gap-2 mt-1.5 text-[10px]">
                    {lf.relPath && (
                      <span
                        className={
                          lf.exists ? "text-emerald-500/90" : "text-zinc-600"
                        }
                      >
                        {lf.source === "docker"
                          ? lf.exists
                            ? "● docker"
                            : "○ docker"
                          : lf.exists
                            ? "● file"
                            : "○ missing"}
                      </span>
                    )}
                    {lf.exists && lf.bytes > 0 && (
                      <span className="text-zinc-600">{formatBytes(lf.bytes)}</span>
                    )}
                  </div>
                </div>
                <div className="flex-1 min-h-0">
                  {lf.note ? (
                    <p className="text-[11px] text-zinc-500 p-3 leading-relaxed">{lf.note}</p>
                  ) : (
                    <LogColumnTail
                      tail={lf.tail}
                      exists={lf.exists}
                      className="text-[10px] leading-relaxed bg-black/40 p-3 h-full max-h-[min(360px,45vh)] overflow-auto whitespace-pre-wrap break-words font-mono text-zinc-400"
                    />
                  )}
                </div>
              </div>
            ))}
          </div>
        </section>

        {data?.voicecodeRoot && (
          <p className="text-[11px] text-zinc-600 font-mono break-all">Root: {data.voicecodeRoot}</p>
        )}
      </main>
    </div>
  );
}
