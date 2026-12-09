import { parse, stringify } from "yaml";

import type { ConfigForm } from "@/types";

const SHANGHAI_TIME_ZONE = "Asia/Shanghai";
const SHANGHAI_INPUT_PATTERN = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(:\d{2})?$/;
const ISO_TIMEZONE_PATTERN = /(?:Z|[+-]\d{2}:\d{2})$/i;
const FIRST_RUN_LOOKBACK_DAYS = 7;

export const DEFAULT_FORM: ConfigForm = {
  host_uid: "524439141",
  cookie: "",
  user_agent:
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/148.0.0.0 Safari/537.36",
  dynamic_start_at: "",
  min_delay: 2.0,
  max_delay: 5.0,
  api_mode: "gemini",
  api_base_url: "https://generativelanguage.googleapis.com",
  api_key: "",
  model: "gemini-4-hydrogen",
  gemini_thinking_level: "",
  max_concurrency: 1,
  request_timeout: 60.0,
  enable_batch_calibration: true,
  jev_enabled: true,
  jev_api_key: "",
  jev_model: "jev-latest",
  jev_confidence_threshold: 0.6,
  reviewer: "",
  show_item_summary: true,
  group_by_topic: true,
  strict_preflight: true,
};

export function parseConfig(raw: string): ConfigForm {
  const data = parse(raw) as Record<string, unknown> | null;
  const scraper = readRecord(data?.scraper);
  const classifier = readRecord(data?.classifier);
  const report = readRecord(data?.report);

  return {
    host_uid: readString(scraper.host_uid, DEFAULT_FORM.host_uid),
    cookie: readString(scraper.cookie, DEFAULT_FORM.cookie),
    user_agent: readString(scraper.user_agent, DEFAULT_FORM.user_agent),
    dynamic_start_at: isoToShanghaiInput(
      readString(scraper.dynamic_start_at, DEFAULT_FORM.dynamic_start_at),
    ),
    min_delay: readNumber(scraper.min_delay, DEFAULT_FORM.min_delay),
    max_delay: readNumber(scraper.max_delay, DEFAULT_FORM.max_delay),
    api_mode: readString(classifier.api_mode, DEFAULT_FORM.api_mode),
    api_base_url: readString(classifier.api_base_url, DEFAULT_FORM.api_base_url),
    api_key: readString(classifier.api_key, DEFAULT_FORM.api_key),
    model: readString(classifier.model, DEFAULT_FORM.model),
    gemini_thinking_level: readString(
      classifier.gemini_thinking_level,
      DEFAULT_FORM.gemini_thinking_level,
    ),
    max_concurrency: readNumber(
      classifier.max_concurrency,
      DEFAULT_FORM.max_concurrency,
    ),
    request_timeout: readNumber(classifier.request_timeout, DEFAULT_FORM.request_timeout),
    enable_batch_calibration: readBoolean(
      classifier.enable_batch_calibration,
      DEFAULT_FORM.enable_batch_calibration,
    ),
    jev_enabled: readBoolean(classifier.jev_enabled, DEFAULT_FORM.jev_enabled),
    jev_api_key: readString(classifier.jev_api_key, DEFAULT_FORM.jev_api_key),
    jev_model: readString(classifier.jev_model, DEFAULT_FORM.jev_model),
    jev_confidence_threshold: readNumber(
      classifier.jev_confidence_threshold,
      DEFAULT_FORM.jev_confidence_threshold,
    ),
    reviewer: readString(report.reviewer, DEFAULT_FORM.reviewer),
    show_item_summary: readBoolean(
      report.show_item_summary,
      DEFAULT_FORM.show_item_summary,
    ),
    group_by_topic: readBoolean(report.group_by_topic, DEFAULT_FORM.group_by_topic),
    strict_preflight: readBoolean(report.strict_preflight, DEFAULT_FORM.strict_preflight),
  };
}

export function withDefaultDynamicStart(value: ConfigForm, now: Date = new Date()) {
  if (value.dynamic_start_at.trim()) return value;
  return {
    ...value,
    dynamic_start_at: defaultDynamicStartInput(now),
  };
}

export function buildConfigYaml(value: ConfigForm) {
  return stringify({
    scraper: {
      host_uid: value.host_uid.trim(),
      cookie: value.cookie,
      user_agent: value.user_agent,
      dynamic_start_at: shanghaiInputToIso(value.dynamic_start_at),
      min_delay: value.min_delay,
      max_delay: value.max_delay,
    },
    classifier: {
      api_mode: value.api_mode,
      api_base_url: value.api_base_url.trim(),
      api_key: value.api_key,
      model: value.model.trim(),
      gemini_thinking_level: value.gemini_thinking_level.trim(),
      max_concurrency: value.max_concurrency,
      request_timeout: value.request_timeout,
      enable_batch_calibration: value.enable_batch_calibration,
      jev_enabled: value.jev_enabled,
      jev_api_key: value.jev_api_key.trim(),
      jev_model: value.jev_model.trim() || "jev-latest",
      jev_confidence_threshold: value.jev_confidence_threshold,
    },
    report: {
      reviewer: value.reviewer.trim(),
      show_item_summary: value.show_item_summary,
      group_by_topic: value.group_by_topic,
      strict_preflight: value.strict_preflight,
    },
  });
}

export function validateForm(value: ConfigForm) {
  const settingsError = validateConfigSettings(value);
  if (settingsError) return settingsError;
  if (!value.host_uid.trim()) return "请先填写 B 站 UID。";
  if (!value.api_key.trim()) return "请先填写 API Key。";
  return "";
}

export function validateConfigSettings(value: ConfigForm) {
  if (value.dynamic_start_at.trim() && !isValidShanghaiInput(value.dynamic_start_at)) {
    return "动态开始时间格式无效，请重新选择东八区时间。";
  }
  if (value.max_delay < value.min_delay) return "最大延迟不能小于最小延迟。";
  return "";
}

export function isoToShanghaiInput(value: string) {
  const trimmed = value.trim();
  if (!trimmed) return "";
  if (!ISO_TIMEZONE_PATTERN.test(trimmed)) {
    return trimmed.slice(0, 16);
  }

  const date = new Date(trimmed);
  if (Number.isNaN(date.getTime())) {
    return trimmed.slice(0, 16);
  }

  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: SHANGHAI_TIME_ZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(date);

  const readPart = (type: string) =>
    parts.find((part) => part.type === type)?.value || "";

  return `${readPart("year")}-${readPart("month")}-${readPart("day")}T${readPart("hour")}:${readPart("minute")}`;
}

export function shanghaiInputToIso(value: string) {
  const trimmed = value.trim();
  if (!trimmed) return "";

  const withoutMilliseconds = trimmed.split(".")[0];
  const withSeconds = withoutMilliseconds.length === 16
    ? `${withoutMilliseconds}:00`
    : withoutMilliseconds;
  return `${withSeconds}+08:00`;
}

export function defaultDynamicStartInput(now: Date = new Date()) {
  const sevenDaysAgo = new Date(now.getTime() - FIRST_RUN_LOOKBACK_DAYS * 86400 * 1000);
  return isoToShanghaiInput(sevenDaysAgo.toISOString());
}

function readRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function readString(value: unknown, fallback: string) {
  return typeof value === "string" ? value : fallback;
}

function readNumber(value: unknown, fallback: number) {
  return typeof value === "number" && Number.isFinite(value) ? value : fallback;
}

function readBoolean(value: unknown, fallback: boolean) {
  return typeof value === "boolean" ? value : fallback;
}

function isValidShanghaiInput(value: string) {
  const trimmed = value.trim();
  if (!SHANGHAI_INPUT_PATTERN.test(trimmed)) return false;

  const date = new Date(shanghaiInputToIso(trimmed));
  if (Number.isNaN(date.getTime())) return false;

  return isoToShanghaiInput(date.toISOString()) === trimmed.slice(0, 16);
}
