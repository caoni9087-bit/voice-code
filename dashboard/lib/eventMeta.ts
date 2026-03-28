export function kindLabel(kind: string): string {
  const map: Record<string, string> = {
    room_job_start: "Room / job started",
    agent_connected: "Agent connected to LiveKit",
    user_in_room: "User already in room",
    participant_connected: "User joined",
    participant_disconnected: "User left",
    audio_subscribed_stt: "Audio → STT pipeline",
    pipeline_start: "Pipeline (VAD→STT→LLM→TTS)",
    stt_whisper_dispatch: "Whisper: audio chunk",
    stt_whisper_result: "Whisper: transcript",
    stt_final: "Final user text (STT)",
    conversation_item: "Chat message",
    agent_state: "Agent state",
    tts_synth_done: "TTS synthesis done",
    llm_bridge_request: "LLM bridge request",
  };
  return map[kind] ?? kind;
}

export function kindAccent(kind: string): string {
  if (kind.startsWith("room_") || kind === "agent_connected") return "border-l-emerald-500";
  if (kind.startsWith("participant") || kind === "user_in_room") return "border-l-sky-500";
  if (kind.startsWith("stt_")) return "border-l-amber-500";
  if (kind === "conversation_item") return "border-l-violet-500";
  if (kind === "llm_bridge_request" || kind === "agent_state") return "border-l-fuchsia-500";
  if (kind.startsWith("tts_")) return "border-l-teal-500";
  return "border-l-zinc-500";
}

export function formatTime(ts: unknown): string {
  if (typeof ts !== "number") return "";
  const d = new Date(ts * 1000);
  return d.toLocaleTimeString(undefined, {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}
