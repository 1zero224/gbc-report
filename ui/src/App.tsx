import { invoke } from "@tauri-apps/api/core";
import {
  AlertCircle,
  CalendarDays,
  CheckCircle2,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Clipboard,
  Clock,
  ExternalLink,
  FileCheck2,
  FolderOpen,
  History,
  Moon,
  Play,
  RefreshCw,
  Save,
  Settings2,
  Sun,
  TerminalSquare,
} from "lucide-react";
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { createPortal } from "react-dom";

import { ReviewPanel } from "@/components/review-panel";
import { TitleBar } from "@/components/title-bar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Select } from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Textarea } from "@/components/ui/textarea";
import { WindowFrame } from "@/components/window-frame";
import {
  buildConfigYaml,
  DEFAULT_FORM,
  parseConfig,
  validateConfigSettings,
  validateForm,
  withDefaultDynamicStart,
} from "@/lib/config";
import { formatDateTime, formatRange, readableError, statusText, statusVariant } from "@/lib/format";
import { loadReportForReview, runGenerate, runSidecarOnce, saveReviewAndRerender } from "@/lib/sidecar";
import { hasTauriRuntime } from "@/lib/tauri";
import type { AppPaths, ConfigForm, HistoryItem, ReviewReportData, SidecarEvent, Status } from "@/types";

type WorkspaceView = "config" | "logs" | "review" | "history";
type SaveState = "idle" | "saving" | "saved" | "error";
type CopyState = "idle" | "copying" | "copied";
type ThemeMode = "light" | "dark";
const THEME_STORAGE_KEY = "gbc-report-theme";

function loadInitialTheme(): ThemeMode {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    if (saved === "light" || saved === "dark") return saved;
  } catch {
    // ignore storage errors
  }
  return "dark";
}
type DateParts = {
  year: number;
  month: number;
  day: number;
  hour: number;
  minute: number;
};
type DatePickerSide = "top" | "bottom";
type DatePickerPosition = {
  left: number;
  top: number;
  width: number;
  side: DatePickerSide;
};

const PREVIEW_PATHS: AppPaths = {
  app_dir: "Tauri preview",
  config_path: "",
  state_path: "",
  history_path: "",
  reports_dir: "",
  chrome_profile_dir: "",
};
const DATE_PICKER_MARGIN = 12;
const DATE_PICKER_GAP = 8;
const DATE_PICKER_MIN_WIDTH = 320;
const DATE_PICKER_MAX_WIDTH = 360;
const DATE_PICKER_ESTIMATED_HEIGHT = 382;

function App() {
  const [paths, setPaths] = useState<AppPaths | null>(null);
  const [form, setForm] = useState<ConfigForm>(DEFAULT_FORM);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [status, setStatus] = useState<Status>("idle");
  const [chromeMessage, setChromeMessage] = useState("正在检测浏览器");
  const [logs, setLogs] = useState<string[]>([]);
  const [lastError, setLastError] = useState("");
  const [activeView, setActiveView] = useState<WorkspaceView>("config");
  const [saveState, setSaveState] = useState<SaveState>("idle");
  const [copyFeedback, setCopyFeedback] = useState<{ id: string; state: CopyState } | null>(null);
  const [reviewTarget, setReviewTarget] = useState<HistoryItem | null>(null);
  const [reviewReport, setReviewReport] = useState<ReviewReportData | null>(null);
  const [reviewLoading, setReviewLoading] = useState(false);
  const [reviewSaving, setReviewSaving] = useState(false);
  const [theme, setTheme] = useState<ThemeMode>(loadInitialTheme);

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      window.localStorage.setItem(THEME_STORAGE_KEY, theme);
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  const toggleTheme = useCallback(() => {
    setTheme((current) => (current === "light" ? "dark" : "light"));
  }, []);

  const canGenerate = useMemo(() => {
    return (
      status !== "running" &&
      form.host_uid.trim().length > 0 &&
      form.api_key.trim().length > 0
    );
  }, [form.api_key, form.host_uid, status]);

  const appendLog = useCallback((message: string) => {
    setLogs((current) => [...current.slice(-80), message]);
  }, []);

  const fail = useCallback((message: string) => {
    setStatus("error");
    setLastError(message);
    appendLog(message);
  }, [appendLog]);

  useEffect(() => {
    if (saveState !== "saved") return;

    const timer = window.setTimeout(() => {
      setSaveState("idle");
    }, 1800);

    return () => window.clearTimeout(timer);
  }, [saveState]);

  useEffect(() => {
    if (copyFeedback?.state !== "copied") return;

    const timer = window.setTimeout(() => {
      setCopyFeedback(null);
    }, 1600);

    return () => window.clearTimeout(timer);
  }, [copyFeedback]);

  const refreshHistory = useCallback(async (): Promise<HistoryItem[]> => {
    if (!hasTauriRuntime()) {
      setHistory([]);
      return [];
    }

    const raw = await invoke<string>("read_history");
    const parsed = JSON.parse(raw) as HistoryItem[];
    const list = Array.isArray(parsed) ? parsed : [];
    setHistory(list);
    return list;
  }, []);

  const loadConfig = useCallback(async () => {
    if (!hasTauriRuntime()) {
      const previewForm = withDefaultDynamicStart(DEFAULT_FORM);
      setForm(previewForm);
      return previewForm;
    }

    const raw = await invoke<string>("read_config");
    const parsed = withDefaultDynamicStart(parseConfig(raw));
    setForm(parsed);
    return parsed;
  }, []);

  const saveConfig = useCallback(async ({ silent = false } = {}) => {
    const settingsError = validateConfigSettings(form);
    if (settingsError) {
      setSaveState("error");
      if (silent) {
        setLastError(settingsError);
        appendLog(settingsError);
      } else {
        fail(settingsError);
      }
      return false;
    }

    if (!hasTauriRuntime()) {
      const message = "预览模式不会写入配置";
      setSaveState("error");
      appendLog(message);
      if (!silent) setLastError(message);
      return false;
    }

    try {
      setSaveState("saving");
      await invoke("save_config", { content: buildConfigYaml(form) });
      setSaveState("saved");
      if (!silent) {
        setLastError("");
        setStatus("success");
      }
      appendLog("配置已保存");
      return true;
    } catch (error) {
      const message = readableError(error);
      setSaveState("error");
      if (silent) {
        setLastError(message);
        appendLog(message);
      } else {
        fail(message);
      }
      return false;
    }
  }, [appendLog, fail, form]);

  const saveConfigFromButton = useCallback(() => {
    void saveConfig();
  }, [saveConfig]);

  const checkChrome = useCallback(async (cookie = "") => {
    if (cookie.trim()) {
      setChromeMessage("已填写 Cookie，跳过浏览器登录检测");
      return;
    }

    if (!hasTauriRuntime()) {
      setChromeMessage("桌面运行时预览");
      return;
    }

    try {
      const event = await runSidecarOnce(["check-chrome"]);
      if (event.type === "success") {
        setChromeMessage(`${event.name || "浏览器"} 已就绪`);
      } else if (event.type === "error" || event.type === "progress") {
        setChromeMessage(event.message);
      }
    } catch (error) {
      setChromeMessage(readableError(error));
    }
  }, []);

  useEffect(() => {
    void (async () => {
      try {
        if (!hasTauriRuntime()) {
          setPaths(PREVIEW_PATHS);
          const loadedForm = await loadConfig();
          await refreshHistory();
          await checkChrome(loadedForm.cookie);
          return;
        }

        const loadedPaths = await invoke<AppPaths>("get_app_paths");
        setPaths(loadedPaths);
        const loadedForm = await loadConfig();
        await refreshHistory();
        await checkChrome(loadedForm.cookie);
      } catch (error) {
        setStatus("error");
        setLastError(readableError(error));
      }
    })();
  }, [checkChrome, loadConfig, refreshHistory]);

  const updateField = <K extends keyof ConfigForm>(key: K, value: ConfigForm[K]) => {
    setForm((current) => ({ ...current, [key]: value }));
  };

  const generate = async () => {
    if (!hasTauriRuntime()) {
      fail("请在桌面应用中运行生成。");
      return;
    }

    if (!paths) {
      fail("运行时目录尚未初始化。");
      return;
    }
    const validationError = validateForm(form);
    if (validationError) {
      fail(validationError);
      return;
    }

    setStatus("running");
    setActiveView("logs");
    setLastError("");
    setLogs([]);
    try {
      const saved = await saveConfig({ silent: true });
      if (!saved) {
        setStatus("error");
        return;
      }
      if (form.cookie.trim()) {
        setChromeMessage("已填写 Cookie，跳过浏览器登录检测");
      } else {
        const browser = await runSidecarOnce(["check-chrome"]);
        if (browser.type === "error") throw new Error(browser.message);
        if (browser.type === "success") {
          setChromeMessage(`${browser.name || "浏览器"} 已就绪`);
        } else if (browser.type === "progress") {
          setChromeMessage(browser.message);
        } else {
          setChromeMessage("浏览器检测返回异常");
        }
      }

      const generatedRecord = await runGenerate(paths, handleSidecarEvent, { autoCopy: false });
      const latestHistory = await refreshHistory();
      await loadConfig();
      setStatus((current) => (current === "error" ? "error" : "success"));
      const targetRecord = generatedRecord || latestHistory[0] || null;
      if (targetRecord) {
        await openReview(targetRecord);
      }
    } catch (error) {
      fail(readableError(error));
    }
  };

  const handleSidecarEvent = (event: SidecarEvent) => {
    if (event.type === "progress") appendLog(event.message);
    if (event.type === "success") {
      appendLog(event.message || "生成完成，已自动进入审校页（确认无误后点击复制富文本）");
      setStatus("success");
    }
    if (event.type === "error") fail(event.message);
  };

  const copyRichtext = async (item: HistoryItem) => {
    setLastError("");
    setCopyFeedback({ id: item.id, state: "copying" });
    try {
      if (!hasTauriRuntime()) {
        throw new Error("请在桌面应用中复制富文本。");
      }

      const event = await runSidecarOnce(["copy-richtext", "--richtext", item.richtext_path]);
      if (event.type === "error") throw new Error(event.message);
      appendLog(`${formatDateTime(item.created_at)} 富文本已复制`);
      setCopyFeedback({ id: item.id, state: "copied" });
      setStatus("success");
    } catch (error) {
      setCopyFeedback(null);
      fail(readableError(error));
    }
  };

  const openReview = useCallback(async (item: HistoryItem) => {
    setReviewTarget(item);
    setActiveView("review");
    setLastError("");
    if (!hasTauriRuntime()) {
      setReviewReport(null);
      return;
    }
    setReviewLoading(true);
    try {
      const data = await loadReportForReview(item.json_path);
      setReviewReport(data);
    } catch (error) {
      setReviewReport(null);
      fail(readableError(error));
    } finally {
      setReviewLoading(false);
    }
  }, [fail]);

  const saveReview = useCallback(async (copyToClipboard: boolean) => {
    if (!reviewTarget || !reviewReport) return;
    if (!hasTauriRuntime()) {
      fail("请在桌面应用中保存审校结果。");
      return;
    }
    setReviewSaving(true);
    setLastError("");
    try {
      const event = await saveReviewAndRerender(reviewTarget, reviewReport, copyToClipboard);
      if (event.type === "success" && event.message) {
        appendLog(event.message);
      } else {
        appendLog("审校已保存并重新渲染");
      }
      setStatus("success");
    } catch (error) {
      fail(readableError(error));
    } finally {
      setReviewSaving(false);
    }
  }, [appendLog, fail, reviewReport, reviewTarget]);

  const openLocalPath = async (path: string) => {
    try {
      if (!hasTauriRuntime()) {
        throw new Error("请在桌面应用中打开本地路径。");
      }

      await invoke("open_path", { path });
    } catch (error) {
      fail(readableError(error));
    }
  };

  return (
    <WindowFrame
      titleBar={
        <TitleBar
          title="GBC Report"
          rightSlot={
            <div className="mr-1 flex items-center gap-1.5">
              <ThemeToggle theme={theme} onToggle={toggleTheme} />
              <StatusBadge status={status} />
            </div>
          }
        />
      }
    >
      <div className="flex min-h-0 flex-1 bg-workspace">
        <SideRail
          canGenerate={canGenerate}
          chromeMessage={chromeMessage}
          status={status}
          saveState={saveState}
          activeView={activeView}
          onViewChange={setActiveView}
          onGenerate={generate}
          onSave={saveConfigFromButton}
        />
        <main className="min-w-0 flex-1 overflow-hidden p-4">
          <section className="view-panel h-full" key={activeView}>
            {activeView === "config" ? (
              <ConfigPanel form={form} updateField={updateField} />
            ) : null}
            {activeView === "logs" ? (
              <LogPanel
                logs={logs}
                lastError={lastError}
                canRetry={canGenerate}
                onRetry={generate}
                onOpenConfig={() => setActiveView("config")}
              />
            ) : null}
            {activeView === "review" ? (
              <ReviewPanel
                target={reviewTarget}
                report={reviewReport}
                loading={reviewLoading}
                saving={reviewSaving}
                retrying={status === "running"}
                onChange={setReviewReport}
                onSave={saveReview}
                onOpenHtml={openLocalPath}
                onRetryGenerate={generate}
                onOpenConfig={() => setActiveView("config")}
              />
            ) : null}
            {activeView === "history" ? (
              <HistoryPanel
                history={history}
                copyFeedback={copyFeedback}
                onCopy={copyRichtext}
                onReview={openReview}
                onOpen={openLocalPath}
                onRefresh={refreshHistory}
              />
            ) : null}
          </section>
        </main>
      </div>
    </WindowFrame>
  );
}

function ThemeToggle({ theme, onToggle }: { theme: ThemeMode; onToggle: () => void }) {
  const isDark = theme === "dark";
  return (
    <Button
      size="icon-sm"
      variant="ghost"
      type="button"
      onClick={onToggle}
      title={isDark ? "切换到亮色模式" : "切换到暗色模式"}
      aria-label={isDark ? "切换到亮色模式" : "切换到暗色模式"}
      className="size-8 rounded-md text-primary hover:bg-accent hover:text-primary"
    >
      {isDark ? <Sun className="size-4" /> : <Moon className="size-4" />}
    </Button>
  );
}

function StatusBadge({ status }: { status: Status }) {
  return (
    <Badge variant={statusVariant(status)}>
      {status === "error" ? <AlertCircle /> : <CheckCircle2 />}
      {statusText(status)}
    </Badge>
  );
}

type FieldUpdater = <K extends keyof ConfigForm>(key: K, value: ConfigForm[K]) => void;

function SideRail({
  canGenerate,
  chromeMessage,
  status,
  saveState,
  activeView,
  onViewChange,
  onGenerate,
  onSave,
}: {
  canGenerate: boolean;
  chromeMessage: string;
  status: Status;
  saveState: SaveState;
  activeView: WorkspaceView;
  onViewChange: (view: WorkspaceView) => void;
  onGenerate: () => void;
  onSave: () => void;
}) {
  return (
    <aside className="flex w-64 shrink-0 flex-col border-r border-sidebar-border bg-sidebar px-4 py-4 text-sidebar-foreground">
      <nav className="grid gap-1 text-sm" aria-label="工作区栏目">
        <RailItem icon={<Settings2 />} label="配置" active={activeView === "config"} onClick={() => onViewChange("config")} />
        <RailItem icon={<TerminalSquare />} label="状态日志" active={activeView === "logs"} onClick={() => onViewChange("logs")} />
        <RailItem icon={<FileCheck2 />} label="快速审校" active={activeView === "review"} onClick={() => onViewChange("review")} />
        <RailItem icon={<History />} label="历史生成" active={activeView === "history"} onClick={() => onViewChange("history")} />
      </nav>

      <Separator className="my-5 bg-sidebar-border" />

      <div className="grid gap-3 text-xs">
        <RuntimeLine label="浏览器" value={chromeMessage} />
        <RuntimeLine label="状态" value={statusText(status)} />
      </div>

      <div className="mt-auto grid gap-2 pt-5">
        <Button className="h-11 rounded-lg" disabled={!canGenerate} onClick={onGenerate} type="button">
          <Play className="size-4" />
          {status === "running" ? "运行中" : "生成并审校"}
        </Button>
        <Button
          className="border-sidebar-border bg-background text-sidebar-foreground hover:border-primary/45 hover:bg-accent hover:text-accent-foreground data-[save-state=saved]:border-success-border data-[save-state=saved]:bg-success-bg data-[save-state=saved]:text-success-fg"
          data-save-state={saveState}
          variant="outline"
          disabled={saveState === "saving"}
          onClick={onSave}
          type="button"
        >
          {saveState === "saved" ? <CheckCircle2 className="size-4" /> : <Save className="size-4" />}
          {saveState === "saving" ? "保存中" : saveState === "saved" ? "已保存" : "保存配置"}
        </Button>
      </div>
    </aside>
  );
}

function RailItem({
  icon,
  label,
  active = false,
  onClick,
}: {
  icon: ReactNode;
  label: string;
  active?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      className={`rail-item flex h-9 items-center gap-2 rounded-md px-2 text-left ${active ? "rail-item-active" : "text-sidebar-muted"}`}
      type="button"
      aria-current={active ? "page" : undefined}
      onClick={onClick}
    >
      <span className="[&_svg]:size-4">{icon}</span>
      <span>{label}</span>
    </button>
  );
}

function RuntimeLine({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-md border border-sidebar-border bg-background p-2.5 shadow-2xs">
      <div className="text-[11px] font-medium uppercase tracking-[0.12em] text-sidebar-muted">{label}</div>
      <div className="mt-1 line-clamp-3 break-all text-sidebar-foreground">{value}</div>
    </div>
  );
}

function ConfigPanel({ form, updateField }: { form: ConfigForm; updateField: FieldUpdater }) {
  const [advancedOpen, setAdvancedOpen] = useState(false);

  return (
    <Card className="h-full min-h-0 overflow-hidden">
      <CardHeader className="border-b border-border/80">
        <CardTitle>配置</CardTitle>
        <CardDescription>Cookie 可留空，运行时会打开浏览器登录获取。</CardDescription>
      </CardHeader>
      <CardContent className="min-h-0 overflow-auto p-4">
        <div className="grid grid-cols-2 gap-3">
          <FormField label="UID">
            <Input value={form.host_uid} onChange={(event) => updateField("host_uid", event.target.value)} spellCheck={false} />
          </FormField>
          <FormField label="Model">
            <Input value={form.model} onChange={(event) => updateField("model", event.target.value)} spellCheck={false} />
          </FormField>
          <FormField className="col-span-2" label="API 模式">
            <Select value={form.api_mode} onChange={(event) => updateField("api_mode", event.target.value)}>
              <option value="oai">oai — OpenAI 兼容接口</option>
              <option value="gemini">gemini — Gemini 原生 generateContent</option>
            </Select>
          </FormField>
          <FormField className="col-span-2" label="API Base">
            <Input value={form.api_base_url} onChange={(event) => updateField("api_base_url", event.target.value)} spellCheck={false} />
          </FormField>
          <FormField className="col-span-2" label="API Key">
            <Input type="password" value={form.api_key} onChange={(event) => updateField("api_key", event.target.value)} spellCheck={false} />
          </FormField>
          <FormField className="col-span-2" label="Jev API Key（默认混合路由，留空则仅用主模型）">
            <Input
              type="password"
              value={form.jev_api_key}
              onChange={(event) => updateField("jev_api_key", event.target.value)}
              placeholder="apikey_...（TypeSafe Jev Key）"
              spellCheck={false}
            />
          </FormField>
          <FormField className="col-span-2" label="动态开始时间（东八区）">
            <DateTimePicker
              value={form.dynamic_start_at}
              onChange={(value) => updateField("dynamic_start_at", value)}
            />
          </FormField>
        </div>

        <FormField className="mt-3" label="Cookie">
          <Textarea className="min-h-32 resize-none font-mono text-xs leading-5" value={form.cookie} onChange={(event) => updateField("cookie", event.target.value)} spellCheck={false} />
        </FormField>

        <div className="mt-4 rounded-lg border border-border bg-muted/65 p-3">
          <button
            className="flex w-full items-center justify-between text-sm font-medium text-foreground transition-colors hover:text-primary"
            type="button"
            aria-expanded={advancedOpen}
            onClick={() => setAdvancedOpen((current) => !current)}
          >
            <span>高级设置</span>
            <ChevronDown className={`size-4 transition-transform duration-200 ${advancedOpen ? "rotate-180" : ""}`} />
          </button>
          <div className={`advanced-panel ${advancedOpen ? "advanced-panel-open" : ""}`}>
            <div className="advanced-content">
              <div className="grid grid-cols-2 gap-3 pt-3">
                <NumberField label="并发" value={form.max_concurrency} min={1} step={1} onChange={(value) => updateField("max_concurrency", value)} />
                <NumberField label="请求超时" value={form.request_timeout} min={10} step={5} onChange={(value) => updateField("request_timeout", value)} />
                <NumberField label="最小延迟" value={form.min_delay} min={0} step={0.5} onChange={(value) => updateField("min_delay", value)} />
                <NumberField label="最大延迟" value={form.max_delay} min={0} step={0.5} onChange={(value) => updateField("max_delay", value)} />
                <FormField className="col-span-2" label="默认审核人（自动填入落款）">
                  <Input
                    value={form.reviewer}
                    onChange={(event) => updateField("reviewer", event.target.value)}
                    placeholder="例如 A2u7 / PlutoQiu"
                    spellCheck={false}
                  />
                </FormField>
                <FormField className="col-span-2" label="Gemini 思考档位（可选）">
                  <Select value={form.gemini_thinking_level} onChange={(event) => updateField("gemini_thinking_level", event.target.value)}>
                    <option value="">不指定</option>
                    <option value="minimal">minimal</option>
                    <option value="low">low</option>
                    <option value="medium">medium</option>
                    <option value="high">high</option>
                    <option value="xhigh">xhigh</option>
                  </Select>
                </FormField>
                <div className="col-span-2 rounded-md border border-border bg-background p-2.5">
                  <label className="flex items-center gap-2 text-xs font-medium text-foreground">
                    <input
                      type="checkbox"
                      checked={form.jev_enabled}
                      onChange={(event) => updateField("jev_enabled", event.target.checked)}
                    />
                    启用 Jev + 主模型混合路由（默认开启，填好上方 Jev API Key 即生效）
                  </label>
                  <div className="mt-2.5 grid grid-cols-2 gap-2.5">
                    <FormField label="Jev 模型">
                      <Input
                        value={form.jev_model}
                        onChange={(event) => updateField("jev_model", event.target.value)}
                        placeholder="jev-latest"
                        spellCheck={false}
                      />
                    </FormField>
                    <NumberField
                      label="置信度兜底阈值"
                      value={form.jev_confidence_threshold}
                      min={0.1}
                      step={0.05}
                      onChange={(value) => updateField("jev_confidence_threshold", value)}
                    />
                  </div>
                </div>
                <div className="col-span-2 grid gap-2 pt-1 text-xs text-foreground">
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={form.enable_batch_calibration}
                      onChange={(event) => updateField("enable_batch_calibration", event.target.checked)}
                    />
                    启用二阶段全局批量校准（同类对齐、事件聚类、过期日程清理）
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={form.show_item_summary}
                      onChange={(event) => updateField("show_item_summary", event.target.checked)}
                    />
                    短图文卡片上方输出一句话导读
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={form.group_by_topic}
                      onChange={(event) => updateField("group_by_topic", event.target.checked)}
                    />
                    同分类下相同主题（≥2条）自动按小标题聚合
                  </label>
                  <label className="flex items-center gap-2">
                    <input
                      type="checkbox"
                      checked={form.strict_preflight}
                      onChange={(event) => updateField("strict_preflight", event.target.checked)}
                    />
                    启用发布前质量门禁（拦截整期重复、采集不完整时保留起点）
                  </label>
                </div>
              </div>
            </div>
          </div>
        </div>
      </CardContent>
    </Card>
  );
}

function DateTimePicker({ value, onChange }: { value: string; onChange: (value: string) => void }) {
  const selected = parseDateInput(value);
  const triggerRef = useRef<HTMLButtonElement>(null);
  const popoverRef = useRef<HTMLDivElement>(null);
  const [open, setOpen] = useState(false);
  const [position, setPosition] = useState<DatePickerPosition | null>(null);
  const [viewMonth, setViewMonth] = useState(() => startOfMonth(selected || nowParts()));

  useEffect(() => {
    if (selected) setViewMonth(startOfMonth(selected));
  }, [value]);

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    if (!trigger) return;

    const rect = trigger.getBoundingClientRect();
    const viewportWidth = window.innerWidth || document.documentElement.clientWidth;
    const viewportHeight = window.innerHeight || document.documentElement.clientHeight;
    const popoverHeight = popoverRef.current?.offsetHeight || DATE_PICKER_ESTIMATED_HEIGHT;
    const width = Math.min(
      DATE_PICKER_MAX_WIDTH,
      Math.max(DATE_PICKER_MIN_WIDTH, rect.width),
    );
    const leftLimit = Math.max(DATE_PICKER_MARGIN, viewportWidth - width - DATE_PICKER_MARGIN);
    const left = clamp(rect.left, DATE_PICKER_MARGIN, leftLimit);
    const belowTop = rect.bottom + DATE_PICKER_GAP;
    const aboveTop = rect.top - popoverHeight - DATE_PICKER_GAP;
    const fitsBelow = belowTop + popoverHeight <= viewportHeight - DATE_PICKER_MARGIN;
    const fitsAbove = aboveTop >= DATE_PICKER_MARGIN;
    const side: DatePickerSide = fitsBelow || !fitsAbove ? "bottom" : "top";
    const desiredTop = side === "bottom" ? belowTop : aboveTop;
    const top = clamp(
      desiredTop,
      DATE_PICKER_MARGIN,
      Math.max(DATE_PICKER_MARGIN, viewportHeight - popoverHeight - DATE_PICKER_MARGIN),
    );

    setPosition({ left, top, width, side });
  }, []);

  useLayoutEffect(() => {
    if (open) updatePosition();
  }, [open, updatePosition, value, viewMonth]);

  useEffect(() => {
    if (!open) return;
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);
    return () => {
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [open, updatePosition]);

  const days = buildCalendarDays(viewMonth.year, viewMonth.month);
  const timeValue = selected ? `${pad2(selected.hour)}:${pad2(selected.minute)}` : "00:00";
  const popoverStyle: CSSProperties = position
    ? { left: position.left, top: position.top, width: position.width }
    : {
      left: DATE_PICKER_MARGIN,
      top: DATE_PICKER_MARGIN,
      visibility: "hidden",
      width: DATE_PICKER_MIN_WIDTH,
    };

  const selectDay = (day: DateParts) => {
    const base = selected || nowParts();
    onChange(formatDateInput({ ...day, hour: base.hour, minute: base.minute }));
  };

  const updateTime = (time: string) => {
    const match = /^(\d{1,2}):(\d{1,2})$/.exec(time);
    if (!match) return;
    const base = selected || nowParts();
    onChange(formatDateInput({
      ...base,
      hour: clamp(Number(match[1]), 0, 23),
      minute: clamp(Number(match[2]), 0, 59),
    }));
  };
  const toggleOpen = () => {
    if (open) {
      setOpen(false);
      setPosition(null);
      return;
    }
    updatePosition();
    setOpen(true);
  };

  const popover = open ? (
    <div
      ref={popoverRef}
      className="date-picker-popover"
      data-side={position?.side || "bottom"}
      style={popoverStyle}
    >
      <div className="date-picker-head">
        <Button
          size="icon-sm"
          variant="ghost"
          title="上个月"
          type="button"
          onClick={() => setViewMonth(addMonths(viewMonth, -1))}
        >
          <ChevronLeft />
        </Button>
        <div className="text-sm font-medium text-foreground">
          {viewMonth.year} 年 {viewMonth.month} 月
        </div>
        <Button
          size="icon-sm"
          variant="ghost"
          title="下个月"
          type="button"
          onClick={() => setViewMonth(addMonths(viewMonth, 1))}
        >
          <ChevronRight />
        </Button>
      </div>
      <div className="date-picker-weekdays">
        {["一", "二", "三", "四", "五", "六", "日"].map((item) => (
          <span key={item}>{item}</span>
        ))}
      </div>
      <div className="date-picker-grid">
        {days.map((day) => {
          const isSelected = selected && sameDay(selected, day);
          return (
            <button
              className="date-picker-day"
              data-outside-month={day.month !== viewMonth.month}
              data-selected={Boolean(isSelected)}
              key={`${day.year}-${day.month}-${day.day}`}
              type="button"
              onClick={() => selectDay(day)}
            >
              {day.day}
            </button>
          );
        })}
      </div>
      <div className="date-picker-time">
        <span>时间</span>
        <Input
          type="time"
          value={timeValue}
          onChange={(event) => updateTime(event.target.value)}
        />
      </div>
      <div className="date-picker-actions">
        <Button variant="ghost" size="sm" type="button" onClick={() => onChange(formatDateInput(nowParts()))}>
          现在
        </Button>
        <Button size="sm" type="button" onClick={() => setOpen(false)}>
          确定
        </Button>
      </div>
    </div>
  ) : null;

  return (
    <div className="date-picker">
      <button
        ref={triggerRef}
        className="date-picker-trigger"
        type="button"
        aria-expanded={open}
        onClick={toggleOpen}
      >
        <span className="flex min-w-0 items-center gap-2">
          <CalendarDays className="size-4 text-primary" />
          <span className={selected ? "truncate" : "truncate text-muted-foreground"}>
            {selected ? formatDateDisplay(selected) : "选择开始时间"}
          </span>
        </span>
        <Clock className="size-4 text-muted-foreground" />
      </button>
      {popover ? createPortal(popover, document.body) : null}
    </div>
  );
}

function FormField({ label, className, children }: { label: string; className?: string; children: ReactNode }) {
  return (
    <label className={`grid gap-1.5 ${className || ""}`}>
      <span className="text-xs font-medium text-muted-foreground">{label}</span>
      {children}
    </label>
  );
}

function parseDateInput(value: string): DateParts | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/.exec(value.trim());
  if (!match) return null;
  return {
    year: Number(match[1]),
    month: Number(match[2]),
    day: Number(match[3]),
    hour: Number(match[4]),
    minute: Number(match[5]),
  };
}

function formatDateInput(parts: DateParts) {
  return `${parts.year}-${pad2(parts.month)}-${pad2(parts.day)}T${pad2(parts.hour)}:${pad2(parts.minute)}`;
}

function formatDateDisplay(parts: DateParts) {
  return `${parts.year}-${pad2(parts.month)}-${pad2(parts.day)} ${pad2(parts.hour)}:${pad2(parts.minute)}`;
}

function nowParts() {
  const now = new Date();
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone: "Asia/Shanghai",
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
  }).formatToParts(now);
  const readPart = (type: string) =>
    parts.find((part) => part.type === type)?.value || "0";

  return {
    year: Number(readPart("year")),
    month: Number(readPart("month")),
    day: Number(readPart("day")),
    hour: Number(readPart("hour")),
    minute: Number(readPart("minute")),
  };
}

function startOfMonth(parts: DateParts) {
  return { ...parts, day: 1, hour: 0, minute: 0 };
}

function addMonths(parts: DateParts, offset: number) {
  const date = new Date(parts.year, parts.month - 1 + offset, 1);
  return {
    year: date.getFullYear(),
    month: date.getMonth() + 1,
    day: 1,
    hour: 0,
    minute: 0,
  };
}

function buildCalendarDays(year: number, month: number) {
  const first = new Date(year, month - 1, 1);
  const mondayOffset = (first.getDay() + 6) % 7;
  const start = new Date(year, month - 1, 1 - mondayOffset);
  return Array.from({ length: 42 }, (_, index) => {
    const date = new Date(start);
    date.setDate(start.getDate() + index);
    return {
      year: date.getFullYear(),
      month: date.getMonth() + 1,
      day: date.getDate(),
      hour: 0,
      minute: 0,
    };
  });
}

function sameDay(a: DateParts, b: DateParts) {
  return a.year === b.year && a.month === b.month && a.day === b.day;
}

function pad2(value: number) {
  return String(value).padStart(2, "0");
}

function clamp(value: number, min: number, max: number) {
  return Math.min(max, Math.max(min, value));
}

function NumberField({ label, value, min, step, onChange }: { label: string; value: number; min: number; step: number; onChange: (value: number) => void }) {
  return (
    <FormField label={label}>
      <Input type="number" value={value} min={min} step={step} onChange={(event) => onChange(Number(event.target.value))} />
    </FormField>
  );
}

function LogPanel({
  logs,
  lastError,
  canRetry,
  onRetry,
  onOpenConfig,
}: {
  logs: string[];
  lastError: string;
  canRetry: boolean;
  onRetry: () => void;
  onOpenConfig: () => void;
}) {
  return (
    <Card className="h-full min-h-0 overflow-hidden">
      <CardHeader className="flex-row items-center justify-between border-b border-border/80">
        <CardTitle className="flex items-center gap-2"><TerminalSquare className="size-4" />状态日志</CardTitle>
        {lastError ? (
          <div className="flex items-center gap-1.5">
            <Button size="sm" variant="outline" type="button" onClick={onOpenConfig}>
              <Settings2 className="size-3.5" />
              调整配置
            </Button>
            <Button size="sm" variant="default" type="button" disabled={!canRetry} onClick={onRetry}>
              <RefreshCw className="size-3.5" />
              重试生成
            </Button>
          </div>
        ) : null}
      </CardHeader>
      <CardContent className="min-h-0 flex-1 overflow-auto bg-console p-3 font-mono text-xs leading-5 text-console-foreground">
        {lastError ? <div className="mb-2 rounded-md border border-red-400/50 bg-red-500/15 px-2.5 py-1.5 text-red-200">{lastError}</div> : null}
        {logs.length ? logs.map((line, index) => <p key={`${line}-${index}`} className="break-words">{line}</p>) : <p className="text-console-muted">等待生成</p>}
      </CardContent>
    </Card>
  );
}

function HistoryPanel({
  history,
  copyFeedback,
  onCopy,
  onReview,
  onOpen,
  onRefresh,
}: {
  history: HistoryItem[];
  copyFeedback: { id: string; state: CopyState } | null;
  onCopy: (item: HistoryItem) => void;
  onReview: (item: HistoryItem) => void;
  onOpen: (path: string) => void;
  onRefresh: () => void;
}) {
  return (
    <Card className="h-full min-h-0 overflow-hidden">
      <CardHeader className="flex-row items-center justify-between border-b border-border/80">
        <div>
          <CardTitle>历史生成</CardTitle>
          <CardDescription>复制富文本不会重新生成。</CardDescription>
        </div>
        <Button size="icon-sm" variant="ghost" onClick={onRefresh} title="刷新" type="button"><RefreshCw /></Button>
      </CardHeader>
      <CardContent className="min-h-0 flex-1 overflow-auto p-0">
        {history.length ? history.map((item) => {
          const copyState = copyFeedback?.id === item.id ? copyFeedback.state : "idle";

          return (
            <article className="history-row grid grid-cols-[minmax(0,1fr)_auto] gap-3 border-b border-border/80 px-4 py-3" key={item.id}>
              <div className="min-w-0">
                <div className="truncate text-sm font-medium">{formatDateTime(item.created_at)}</div>
                <div className="mt-1 text-xs text-muted-foreground">{item.dynamic_count} 条 · {formatRange(item.since, item.until)}</div>
              </div>
              <div className="flex items-center gap-1">
                <Button
                  size="icon-sm"
                  variant="ghost"
                  title="快速审校"
                  type="button"
                  onClick={() => onReview(item)}
                >
                  <FileCheck2 />
                </Button>
                <Button
                  size="icon-sm"
                  variant="ghost"
                  className="data-[copy-state=copied]:bg-success-bg data-[copy-state=copied]:text-success-fg"
                  data-copy-state={copyState}
                  title={copyState === "copied" ? "已复制" : "复制富文本"}
                  type="button"
                  disabled={copyState === "copying"}
                  onClick={() => onCopy(item)}
                >
                  {copyState === "copied" ? <CheckCircle2 /> : <Clipboard />}
                </Button>
                <Button size="icon-sm" variant="ghost" title="打开 HTML" type="button" onClick={() => onOpen(item.html_path)}><ExternalLink /></Button>
                <Button size="icon-sm" variant="ghost" title="打开目录" type="button" onClick={() => onOpen(item.report_dir)}><FolderOpen /></Button>
              </div>
            </article>
          );
        }) : <div className="grid h-28 place-items-center text-sm text-muted-foreground">暂无生成记录</div>}
      </CardContent>
    </Card>
  );
}

export default App;
