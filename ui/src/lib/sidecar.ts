import { invoke } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";

import type { AppPaths, HistoryItem, ReviewReportData, SidecarEvent } from "@/types";

type EventHandler = (event: SidecarEvent) => void;

export async function runGenerate(
  paths: AppPaths,
  onEvent: EventHandler,
  { autoCopy = false }: { autoCopy?: boolean } = {},
): Promise<HistoryItem | null> {
  let generated: HistoryItem | null = null;
  const args = [
    "generate",
    "--config",
    paths.config_path,
    "--state",
    paths.state_path,
    "--history",
    paths.history_path,
    "--reports-dir",
    paths.reports_dir,
  ];
  if (!autoCopy) {
    args.push("--no-copy");
  }

  const code = await runSidecarStreaming(args, (event) => {
    if (event.type === "success" && event.id && event.json_path) {
      generated = {
        id: event.id,
        created_at: event.created_at || "",
        since: event.since || "",
        until: event.until || "",
        dynamic_count: event.dynamic_count || 0,
        report_dir: event.report_dir || "",
        markdown_path: event.markdown_path || "",
        html_path: event.html_path || "",
        richtext_path: event.richtext_path || "",
        json_path: event.json_path,
      };
    }
    onEvent(event);
  });

  if (code !== 0) {
    throw new Error(`sidecar exited with code ${code}`);
  }
  return generated;
}

export async function loadReportForReview(jsonPath: string): Promise<ReviewReportData> {
  const event = await runSidecarOnce(["load-report", "--json", jsonPath]);
  if (event.type === "error") {
    throw new Error(event.message);
  }
  if (event.type !== "report") {
    throw new Error("未收到有效的报告审校数据。");
  }
  return event.data;
}

export async function saveReviewAndRerender(
  item: HistoryItem,
  report: ReviewReportData,
  copyToClipboard: boolean,
): Promise<SidecarEvent> {
  const payload = {
    highlights: report.highlights,
    issue_title: report.issue_title,
    reviewer: report.reviewer,
    show_item_summary: report.show_item_summary,
    group_by_topic: report.group_by_topic,
    items: report.dynamics.map((d) => ({
      dynamic_id: d.source.dynamic_id,
      label: d.label,
      member: d.member,
      topic: d.topic,
      summary: d.summary,
      caption: d.caption || "",
      excluded: d.excluded,
      exclude_reason: d.exclude_reason || "",
    })),
  };
  const encoded = encodeUtf8Base64(JSON.stringify(payload));
  const args = [
    "save-review",
    "--json",
    item.json_path,
    "--markdown",
    item.markdown_path,
    "--html",
    item.html_path,
    "--richtext",
    item.richtext_path,
    "--payload-b64",
    encoded,
  ];
  if (copyToClipboard) {
    args.push("--copy");
  }
  const event = await runSidecarOnce(args);
  if (event.type === "error") {
    throw new Error(event.message);
  }
  return event;
}

function encodeUtf8Base64(value: string): string {
  const bytes = new TextEncoder().encode(value);
  let binary = "";
  for (let i = 0; i < bytes.length; i += 1) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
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
