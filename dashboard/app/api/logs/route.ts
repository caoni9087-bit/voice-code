import { spawnSync } from "child_process";
import fs from "fs";
import path from "path";
import { NextResponse } from "next/server";

import { LOG_FILE_DEFS } from "@/lib/logFilesConfig";

export const dynamic = "force-dynamic";
export const revalidate = 0;

const VOICECODE_ROOT = path.resolve(process.cwd(), "..");

const TAIL_LINES: Record<string, number> = {
  agent: 320,
  llm_server: 220,
  voicecode_events: 200,
};

function readTailAbs(abs: string, maxLines: number): { tail: string; exists: boolean; bytes: number } {
  try {
    if (!fs.existsSync(abs)) {
      return { tail: "", exists: false, bytes: 0 };
    }
    const st = fs.statSync(abs);
    const raw = fs.readFileSync(abs, "utf8");
    const lines = raw.split("\n");
    return {
      tail: lines.slice(-maxLines).join("\n"),
      exists: true,
      bytes: st.size,
    };
  } catch {
    return { tail: "", exists: false, bytes: 0 };
  }
}

function readJsonlEvents(abs: string, maxLines: number): Record<string, unknown>[] {
  const { tail, exists } = readTailAbs(abs, maxLines);
  if (!exists || !tail.trim()) return [];
  const out: Record<string, unknown>[] = [];
  for (const line of tail.split("\n")) {
    const t = line.trim();
    if (!t) continue;
    try {
      out.push(JSON.parse(t) as Record<string, unknown>);
    } catch {
      /* skip */
    }
  }
  return out;
}

function readDockerLogs(container: string, tailLines: number): { text: string; ok: boolean; error?: string } {
  const r = spawnSync("docker", ["logs", "--tail", String(tailLines), container], {
    encoding: "utf8",
    maxBuffer: 12 * 1024 * 1024,
    timeout: 20_000,
  });
  const stdout = r.stdout ?? "";
  const stderr = r.stderr ?? "";
  if (r.error) {
    return { text: "", ok: false, error: `docker: ${r.error.message}` };
  }
  if (r.status !== 0) {
    const hint = stderr.trim() || stdout.trim() || `exit ${r.status}`;
    return {
      text: "",
      ok: false,
      error: hint.includes("No such container")
        ? `No container named "${container}". Is LiveKit running? (${hint})`
        : hint,
    };
  }
  const combined = (stdout + (stderr ? (stdout ? "\n" : "") + stderr : "")).trimEnd();
  return { text: combined, ok: true };
}

export async function GET() {
  const eventsPath =
    process.env.VOICECODE_EVENTS_FILE ||
    path.join(VOICECODE_ROOT, ".logs", "voicecode_events.jsonl");

  let events: Record<string, unknown>[] = [];
  try {
    if (fs.existsSync(eventsPath)) {
      const raw = fs.readFileSync(eventsPath, "utf8");
      const lines = raw.split("\n").filter(Boolean);
      const tail = lines.slice(-800);
      for (const line of tail) {
        try {
          events.push(JSON.parse(line) as Record<string, unknown>);
        } catch {
          /* skip */
        }
      }
    } else {
      const fallback = path.join(VOICECODE_ROOT, ".logs", "voicecode_events.jsonl");
      events = readJsonlEvents(fallback, 800);
    }
  } catch {
    events = [];
  }

  events.sort((a, b) => {
    const ta = typeof a.ts === "number" ? a.ts : 0;
    const tb = typeof b.ts === "number" ? b.ts : 0;
    return ta - tb;
  });

  const livekitContainer =
    (process.env.VOICECODE_LIVEKIT_DOCKER_CONTAINER || "").trim() || "livekit-server";

  const logFiles = LOG_FILE_DEFS.map((def) => {
    if (def.dockerContainer) {
      const name = def.id === "livekit" ? livekitContainer : def.dockerContainer;
      const n = def.dockerTailLines ?? 200;
      const dr = readDockerLogs(name, n);
      if (dr.ok) {
        return {
          id: def.id,
          title: def.title,
          subtitle: def.subtitle,
          relPath: `docker logs --tail ${n} ${name}`,
          tail: dr.text,
          exists: true,
          bytes: dr.text.length,
          note: null as string | null,
          source: "docker" as const,
        };
      }
      return {
        id: def.id,
        title: def.title,
        subtitle: def.subtitle,
        relPath: `docker logs ${name}`,
        tail: "",
        exists: false,
        bytes: 0,
        note: dr.error ?? "Could not read docker logs",
        source: "docker" as const,
      };
    }

    if (!def.relPath) {
      return {
        id: def.id,
        title: def.title,
        subtitle: def.subtitle,
        relPath: null as string | null,
        tail: "",
        exists: false,
        bytes: 0,
        note: null as string | null,
        source: "file" as const,
      };
    }
    const abs = path.join(VOICECODE_ROOT, def.relPath);
    const max = TAIL_LINES[def.id] ?? 200;
    const { tail, exists, bytes } = readTailAbs(abs, max);
    return {
      id: def.id,
      title: def.title,
      subtitle: def.subtitle,
      relPath: def.relPath,
      tail,
      exists,
      bytes,
      note: null as string | null,
      source: "file" as const,
    };
  });

  return NextResponse.json({
    events,
    logFiles,
    voicecodeRoot: VOICECODE_ROOT,
    logFileCount: LOG_FILE_DEFS.length,
  });
}
