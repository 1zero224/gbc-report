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
  manifest_api_url: string;
  manifest_api_token: string;
  api_mode: string;
  api_base_url: string;
  api_key: string;
  model: string;
  gemini_thinking_level: string;
  max_concurrency: number;
  request_timeout: number;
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
    };

export type Status = "idle" | "running" | "success" | "error";
