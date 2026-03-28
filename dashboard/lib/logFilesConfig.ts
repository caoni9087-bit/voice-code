/** Canonical voicecode-related logs under repo `.logs/` (see scripts/start_voicecode_stack.sh). */

export type LogFileDef = {
  id: string;
  /** Path relative to voicecode root */
  relPath: string | null;
  title: string;
  subtitle: string;
  /** When set, tail is loaded via ``docker logs --tail N <name>`` */
  dockerContainer?: string;
  dockerTailLines?: number;
};

export const LOG_FILE_DEFS: LogFileDef[] = [
  {
    id: "agent",
    relPath: ".logs/agent.log",
    title: "Agent worker",
    subtitle: "main.py dev · LiveKit worker, STT/TTS/LLM client",
  },
  {
    id: "llm_server",
    relPath: ".logs/llm_server.log",
    title: "LLM bridge",
    subtitle: "llm_server.py · OpenAI-compatible HTTP",
  },
  {
    id: "voicecode_events",
    relPath: ".logs/voicecode_events.jsonl",
    title: "Structured events",
    subtitle: "JSONL · same pipeline as Event timeline above",
  },
  {
    id: "livekit",
    relPath: null,
    title: "LiveKit server",
    subtitle: "Docker container (default name: livekit-server)",
    dockerContainer: "livekit-server",
    dockerTailLines: 280,
  },
];
