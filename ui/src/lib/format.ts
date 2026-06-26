import type { Status } from "@/types";

const SHANGHAI_TIME_ZONE = "Asia/Shanghai";

export function readableError(error: unknown) {
  return error instanceof Error ? error.message : String(error);
}

export function statusText(status: Status) {
  if (status === "running") return "生成中";
  if (status === "success") return "已就绪";
  if (status === "error") return "需要处理";
  return "待生成";
}

export function statusVariant(status: Status) {
  if (status === "success") return "success";
  if (status === "error") return "destructive";
  if (status === "running") return "warning";
  return "outline";
}

export function formatDateTime(value: string) {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;

  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: SHANGHAI_TIME_ZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hour12: false,
  }).format(date);
}

export function formatRange(since: string, until: string) {
  return `${formatDateTime(since)} 至 ${formatDateTime(until)}`;
}
