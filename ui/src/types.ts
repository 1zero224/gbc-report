export type AppPaths = {
  app_dir: string;
  config_path: string;
  state_path: string;
  history_path: string;
  reports_dir: string;
  chrome_profile_dir: string;
};

export type ConfigForm = {
  host_uid: string;
  cookie: string;
  user_agent: string;
  dynamic_start_at: string;
  min_delay: number;
  max_delay: number;
  api_mode: string;
  api_base_url: string;
  api_key: string;
  model: string;
  gemini_thinking_level: string;
  max_concurrency: number;
  request_timeout: number;
  enable_batch_calibration: boolean;
  jev_enabled: boolean;
  jev_api_key: string;
  jev_model: string;
  jev_confidence_threshold: number;
  reviewer: string;
  show_item_summary: boolean;
  group_by_topic: boolean;
  strict_preflight: boolean;
};

export type PreflightSummary = {
  total_scraped?: number;
  deduped_count?: number;
  overlap_ratio?: number;
  high_overlap?: boolean;
  window_incomplete?: boolean;
  window_since?: string;
  window_until?: string;
  actual_oldest?: string;
  actual_newest?: string;
  total_included?: number;
  excluded_count?: number;
  scraped_video_count?: number;
  video_count?: number;
  scraped_article_count?: number;
  article_count?: number;
  failed_count?: number;
  error_samples?: string[];
  warnings?: string[];
  usage?: {
    llm_calls?: number;
    llm_retries?: number;
    llm_input_tokens?: number;
    llm_cached_tokens?: number;
    llm_output_tokens?: number;
    llm_thinking_tokens?: number;
    llm_images_sent?: number;
    jev_calls?: number;
    jev_retries?: number;
    jev_input_tokens?: number;
    jev_output_tokens?: number;
    jev_images_sent?: number;
    jev_routed_direct?: number;
    jev_escalated_llm?: number;
    elapsed_seconds?: number;
  };
};

export type ReviewDynamicSource = {
  dynamic_id: string;
  dynamic_type: number;
  timestamp: number;
  content?: string;
  title?: string;
  description?: string;
  bvid?: string;
  cover_url?: string;
  duration?: number;
  external_url?: string;
  likes?: number;
  comments?: number;
  reposts?: number;
  media?: Array<{ url: string }>;
  user?: { uname?: string };
  origin?: ReviewDynamicSource;
};

export type ReviewDynamicItem = {
  label: string;
  reasoning?: string;
  summary: string;
  caption?: string;
  member: string;
  topic: string;
  importance?: number;
  excluded: boolean;
  exclude_reason?: string;
  source: ReviewDynamicSource;
};

export type ReviewReportData = {
  highlights: string[];
  preflight?: PreflightSummary;
  issue_title: string;
  reviewer: string;
  show_item_summary: boolean;
  group_by_topic: boolean;
  dynamics: ReviewDynamicItem[];
};

export type HistoryItem = {
  id: string;
  created_at: string;
  since: string;
  until: string;
  dynamic_count: number;
  report_dir: string;
  markdown_path: string;
  html_path: string;
  richtext_path: string;
  json_path: string;
};

export type SidecarEvent =
  | {
      type: "progress";
      phase?: string;
      message: string;
    }
  | ({
      type: "success";
      message?: string;
      name?: string;
      path?: string;
    } & Partial<HistoryItem>)
  | {
      type: "error";
      code: string;
      message: string;
    }
  | {
      type: "history";
      items: HistoryItem[];
    }
  | {
      type: "report";
      data: ReviewReportData;
    };

export type Status = "idle" | "running" | "success" | "error";
