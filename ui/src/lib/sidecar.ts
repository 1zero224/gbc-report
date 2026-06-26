import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

import type { AppPaths, SidecarEvent } from "@/types";

type EventHandler = (event: SidecarEvent) => void;

export async function runGenerate(paths: AppPaths, onEvent: EventHandler) {
  const code = await runSidecarStreaming(
    [
      "generate",
      "--config",
      paths.config_path,
      "--state",
      paths.state_path,
      "--history",
      paths.history_path,
      "--reports-dir",
      paths.reports_dir,
    ],
    onEvent,
  );

  if (code !== 0) {
    throw new Error(`sidecar exited with code ${code}`);
  }
}

export async function runSidecarOnce(args: string[]): Promise<SidecarEvent> {
  const events: SidecarEvent[] = [];
  await runSidecarStreaming(args, (event) => {
    events.push(event);
  });

  return (
    events[events.length - 1] || {
      type: "error",
      code: "empty_sidecar_output",
      message: "sidecar 未返回结果。",
    }
  );
}

export async function runSidecarStreaming(args: string[], onEvent: EventHandler) {
  let buffer = "";
  let sidecarError = "";
  const streamId = `${Date.now()}-${Math.random().toString(16).slice(2)}`;
  const handleEvent = (event: SidecarEvent) => {
    if (event.type === "error") {
      sidecarError = event.message;
    }
    onEvent(event);
  };

  const unlistenLine = await listen<{
    stream_id: string;
    stream: "stdout" | "stderr";
    line: string;
  }>("sidecar-line", (event) => {
    if (event.payload.stream_id !== streamId) return;
    if (event.payload.stream === "stdout") {
      buffer = consumeJsonLines(`${event.payload.line}\n`, buffer, handleEvent);
      return;
    }
    if (event.payload.line.trim()) {
      handleEvent({
        type: "progress",
        phase: "stderr",
        message: event.payload.line.trim(),
      });
    }
  });

  try {
    const code = await invoke<number>("run_sidecar", {
      request: { args, stream_id: streamId },
    });
    if (buffer.trim()) {
      consumeJsonLines("\n", buffer, handleEvent);
    }
    if (code !== 0) {
      throw new Error(sidecarError || `sidecar exited with code ${code}`);
    }
    return code;
  } finally {
    unlistenLine();
  }
}

function consumeJsonLines(incoming: string, previous: string, onEvent: EventHandler) {
  const combined = previous + incoming;
  const lines = combined.split(/\r?\n/);
  const rest = lines.pop() || "";

  for (const line of lines) {
    if (!line.trim()) continue;
    try {
      onEvent(JSON.parse(line) as SidecarEvent);
    } catch {
      onEvent({ type: "progress", phase: "raw", message: line });
    }
  }

  return rest;
}
