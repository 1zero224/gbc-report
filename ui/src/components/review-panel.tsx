import {
  AlertTriangle,
  CheckCircle2,
  Clipboard,
  ExternalLink,
  Eye,
  EyeOff,
  FileText,
  Pencil,
  Plus,
  RefreshCw,
  Save,
  Settings2,
  Trash2,
} from "lucide-react";
import { useMemo, useState } from "react";

import { ArticlePreview } from "@/components/article-preview";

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
import type { HistoryItem, ReviewDynamicItem, ReviewReportData } from "@/types";

const CATEGORIES = [
  "本周日程",
  "刺团情报",
  "动画情报",
  "周边情报",
  "成员动态",
  "其它",
] as const;

const MEMBERS = ["综合", "理名", "夕莉", "朱李", "美怜", "凪都"] as const;

type FilterTab = "all" | "excluded" | (typeof CATEGORIES)[number];
type ReviewMode = "edit" | "preview";

type ReviewPanelProps = {
  target: HistoryItem | null;
  report: ReviewReportData | null;
  loading: boolean;
  saving: boolean;
  retrying?: boolean;
  onChange: (next: ReviewReportData) => void;
  onSave: (copyToClipboard: boolean) => void;
  onOpenHtml?: (path: string) => void;
  onRetryGenerate?: () => void;
  onOpenConfig?: () => void;
};

export function ReviewPanel({
  target,
  report,
  loading,
  saving,
  retrying = false,
  onChange,
  onSave,
  onOpenHtml,
  onRetryGenerate,
  onOpenConfig,
}: ReviewPanelProps) {
  const [filter, setFilter] = useState<FilterTab>("all");
  const [mode, setMode] = useState<ReviewMode>("edit");

  const counts = useMemo(() => {
    const result: Record<string, number> = { all: 0, excluded: 0 };
    for (const cat of CATEGORIES) result[cat] = 0;
    if (!report) return result;
    for (const item of report.dynamics) {
      if (item.excluded) {
        result.excluded += 1;
      } else {
        result.all += 1;
        result[item.label] = (result[item.label] || 0) + 1;
      }
    }
    return result;
  }, [report]);

  const visibleItems = useMemo(() => {
    if (!report) return [];
    return report.dynamics
      .map((item, index) => ({ item, index }))
      .filter(({ item }) => {
        if (filter === "excluded") return item.excluded;
        if (filter === "all") return !item.excluded;
        return !item.excluded && item.label === filter;
      });
  }, [filter, report]);

  if (loading) {
    return (
      <Card className="h-full min-h-0 overflow-hidden">
        <CardHeader className="border-b border-border/80">
          <CardTitle>快速审校</CardTitle>
          <CardDescription>正在加载分类报告...</CardDescription>
        </CardHeader>
        <CardContent className="grid h-40 place-items-center text-sm text-muted-foreground">
          加载中...
        </CardContent>
      </Card>
    );
  }

  if (!target || !report) {
    return (
      <Card className="h-full min-h-0 overflow-hidden">
        <CardHeader className="border-b border-border/80">
          <CardTitle>快速审校</CardTitle>
          <CardDescription>
            请在「历史生成」中点击任意一条记录的审校按钮，或在完成新一次生成后直接进入审校。
          </CardDescription>
        </CardHeader>
        <CardContent className="grid h-40 place-items-center text-sm text-muted-foreground">
          尚未选择要审校的周报
        </CardContent>
      </Card>
    );
  }

  const updateItem = (index: number, patch: Partial<ReviewDynamicItem>) => {
    const nextDynamics = report.dynamics.map((item, i) => {
      if (i !== index) return item;
      const merged = { ...item, ...patch };
      if (merged.label === "成员动态" && !merged.member) {
        merged.member = "综合";
      } else if (merged.label !== "成员动态") {
        merged.member = "";
      }
      return merged;
    });
    onChange({ ...report, dynamics: nextDynamics });
  };

  const updateHighlight = (index: number, value: string) => {
    const next = report.highlights.map((h, i) => (i === index ? value : h));
    onChange({ ...report, highlights: next });
  };

  const removeHighlight = (index: number) => {
    onChange({
      ...report,
      highlights: report.highlights.filter((_, i) => i !== index),
    });
  };

  const addHighlight = () => {
    if (report.highlights.length >= 5) return;
    onChange({ ...report, highlights: [...report.highlights, ""] });
  };

  const preflight = report.preflight;
  const warnings = preflight?.warnings || [];
  const criticalAlert = Boolean(
    preflight?.window_incomplete || preflight?.high_overlap || (preflight?.failed_count || 0) > 0,
  );
  const scrapedVideos = preflight?.scraped_video_count ?? preflight?.video_count ?? 0;
  const includedVideos = preflight?.video_count ?? 0;
  const scrapedArticles = preflight?.scraped_article_count ?? preflight?.article_count ?? 0;
  const includedArticles = preflight?.article_count ?? 0;

  return (
    <Card className="flex h-full min-h-0 flex-col overflow-hidden">
      <CardHeader className="flex-row items-center justify-between gap-3 border-b border-border/80">
        <div className="min-w-0">
          <CardTitle className="truncate">
            快速审校 · {report.issue_title || target.id}
          </CardTitle>
          <CardDescription className="mt-1">
            收录 {counts.all} 条 · 已剔除 {counts.excluded} 条
            {preflight?.deduped_count
              ? ` · 自动去重 ${preflight.deduped_count} 条`
              : ""}
            {" · 确认无误后点击右侧复制富文本"}
          </CardDescription>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <div
            role="tablist"
            aria-label="审校视图切换"
            className="inline-flex items-center gap-1 rounded-lg border border-border bg-secondary/90 p-1 shadow-inner"
          >
            <button
              type="button"
              role="tab"
              aria-selected={mode === "edit"}
              onClick={() => setMode("edit")}
              className={`inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-xs transition-all ${
                mode === "edit"
                  ? "bg-primary font-semibold text-primary-foreground shadow-sm"
                  : "font-medium text-foreground/75 hover:bg-background/85 hover:text-foreground"
              }`}
            >
              <Pencil className="size-3.5" />
              审校编辑
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "preview"}
              onClick={() => setMode("preview")}
              className={`inline-flex h-7 items-center gap-1.5 rounded-md px-3 text-xs transition-all ${
                mode === "preview"
                  ? "bg-primary font-semibold text-primary-foreground shadow-sm"
                  : "font-medium text-foreground/75 hover:bg-background/85 hover:text-foreground"
              }`}
            >
              <FileText className="size-3.5" />
              专栏预览
            </button>
          </div>
          {onOpenHtml && target.html_path ? (
            <Button
              size="icon-sm"
              variant="outline"
              title="在浏览器中打开 HTML 预览"
              onClick={() => onOpenHtml(target.html_path)}
              type="button"
            >
              <ExternalLink className="size-3.5" />
            </Button>
          ) : null}
          <Button
            size="sm"
            variant="outline"
            disabled={saving}
            onClick={() => onSave(false)}
            type="button"
          >
            <Save className="size-3.5" />
            {saving ? "保存中" : "保存重渲染"}
          </Button>
          <Button
            size="sm"
            disabled={saving}
            onClick={() => onSave(true)}
            type="button"
          >
            <Clipboard className="size-3.5" />
            保存并复制富文本
          </Button>
        </div>
      </CardHeader>

      <CardContent className="min-h-0 flex-1 space-y-4 overflow-auto p-4">
        {mode === "preview" ? (
          <ArticlePreview report={report} />
        ) : (
          <>
        {preflight ? (
          <div
            className={`rounded-lg border p-3 text-xs ${
              criticalAlert
                ? "border-danger-border bg-danger-bg text-danger-fg"
                : warnings.length > 0
                  ? "border-warning-border bg-warning-bg text-warning-fg"
                  : "border-success-border bg-success-bg text-success-fg"
            }`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-1.5 font-medium">
                {criticalAlert || warnings.length > 0 ? (
                  <AlertTriangle className="size-4" />
                ) : (
                  <CheckCircle2 className="size-4" />
                )}
                <span>
                  {criticalAlert
                    ? "严重质检告警（请先核查或重试采集）"
                    : warnings.length > 0
                      ? "发布前质检提醒（Preflight）"
                      : "发布前质检通过（Preflight）"}
                </span>
              </div>
              {criticalAlert ? (
                <div className="flex items-center gap-1.5">
                  {onOpenConfig ? (
                    <Button
                      size="sm"
                      variant="outline"
                      type="button"
                      onClick={onOpenConfig}
                      className="h-7 text-xs"
                    >
                      <Settings2 className="size-3" />
                      调整开始时间
                    </Button>
                  ) : null}
                  {onRetryGenerate ? (
                    <Button
                      size="sm"
                      variant="default"
                      type="button"
                      disabled={retrying}
                      onClick={onRetryGenerate}
                      className="h-7 text-xs"
                    >
                      <RefreshCw className="size-3" />
                      {retrying ? "采集中" : "重新采集生成"}
                    </Button>
                  ) : null}
                </div>
              ) : null}
            </div>

            <div className="mt-2 flex flex-wrap gap-2 text-[11px] opacity-90">
              {preflight.window_since && preflight.window_until ? (
                <Badge variant="outline">
                  目标窗口：{preflight.window_since.slice(5, 16)} ~ {preflight.window_until.slice(5, 16)}
                </Badge>
              ) : null}
              {preflight.actual_oldest && preflight.actual_newest ? (
                <Badge variant="outline">
                  实际抓取：{preflight.actual_oldest.slice(5)} ~ {preflight.actual_newest.slice(5)}
                </Badge>
              ) : null}
              <Badge variant={scrapedVideos > includedVideos ? "destructive" : "outline"}>
                视频覆盖：{includedVideos}/{scrapedVideos}
              </Badge>
              <Badge variant={scrapedArticles > includedArticles ? "destructive" : "outline"}>
                专栏覆盖：{includedArticles}/{scrapedArticles}
              </Badge>
              {typeof preflight.overlap_ratio === "number" ? (
                <Badge variant={preflight.high_overlap ? "destructive" : "outline"}>
                  上期重合度：{Math.round(preflight.overlap_ratio * 100)}%
                </Badge>
              ) : null}
              {preflight.usage && (preflight.usage.llm_calls || preflight.usage.jev_calls) ? (
                <>
                  <Badge variant="outline">
                    主模型：{preflight.usage.llm_calls || 0}次 · 入{(preflight.usage.llm_input_tokens || 0).toLocaleString()} / 出{(preflight.usage.llm_output_tokens || 0).toLocaleString()}
                    {preflight.usage.llm_thinking_tokens
                      ? ` / 思${preflight.usage.llm_thinking_tokens.toLocaleString()}`
                      : ""}
                  </Badge>
                  {preflight.usage.jev_calls ? (
                    <Badge variant="outline">
                      Jev：{preflight.usage.jev_calls}次 · 直出{preflight.usage.jev_routed_direct || 0} / 转主模型{preflight.usage.jev_escalated_llm || 0} · 入{(preflight.usage.jev_input_tokens || 0).toLocaleString()}
                    </Badge>
                  ) : null}
                  {preflight.usage.elapsed_seconds ? (
                    <Badge variant="outline">
                      耗时：{preflight.usage.elapsed_seconds}s
                    </Badge>
                  ) : null}
                </>
              ) : null}
            </div>

            {warnings.length > 0 ? (
              <ul className="mt-2 list-disc space-y-0.5 pl-4">
                {warnings.map((w, idx) => (
                  <li key={`${w}-${idx}`}>{w}</li>
                ))}
              </ul>
            ) : null}
          </div>
        ) : null}

        <div className="grid grid-cols-2 gap-3 rounded-lg border border-border bg-muted/55 p-3">
          <label className="grid gap-1 text-xs">
            <span className="text-muted-foreground">周报标题（自动期号）</span>
            <Input
              value={report.issue_title}
              onChange={(e) => onChange({ ...report, issue_title: e.target.value })}
              placeholder="刺刺周报—2026/12 第1期"
            />
          </label>
          <label className="grid gap-1 text-xs">
            <span className="text-muted-foreground">审核人</span>
            <Input
              value={report.reviewer}
              onChange={(e) => onChange({ ...report, reviewer: e.target.value })}
              placeholder="例如 A2u7 / PlutoQiu"
            />
          </label>
          <label className="flex items-center gap-2 text-xs text-foreground">
            <input
              type="checkbox"
              checked={report.show_item_summary}
              onChange={(e) =>
                onChange({ ...report, show_item_summary: e.target.checked })
              }
            />
            卡片上方输出极简附注（仅显示已填写的附注）
          </label>
          <label className="flex items-center gap-2 text-xs text-foreground">
            <input
              type="checkbox"
              checked={report.group_by_topic}
              onChange={(e) =>
                onChange({ ...report, group_by_topic: e.target.checked })
              }
            />
            同分类下相同主题（≥2条）自动聚合
          </label>
        </div>

        <div className="rounded-lg border border-border bg-muted/55 p-3">
          <div className="mb-2 flex items-center justify-between">
            <span className="text-xs font-medium text-foreground">
              本期重点摘要（Highlights，建议 10~26 字、逗号/空格断句且不含“今晚/今日”）
            </span>
            <Button
              size="sm"
              variant="ghost"
              disabled={report.highlights.length >= 5}
              onClick={addHighlight}
              type="button"
            >
              <Plus className="size-3.5" />
              添加
            </Button>
          </div>
          <div className="space-y-2">
            {report.highlights.map((hl, idx) => {
              const tooLong = hl.trim().length > 26;
              return (
                <div className="flex items-center gap-2" key={idx}>
                  <Input
                    value={hl}
                    onChange={(e) => updateHighlight(idx, e.target.value)}
                    placeholder={`重点摘要 ${idx + 1}`}
                  />
                  <span
                    className={`w-12 shrink-0 text-right text-[11px] ${
                      tooLong ? "font-medium text-warning-fg" : "text-muted-foreground"
                    }`}
                  >
                    {hl.trim().length}字
                  </span>
                  <Button
                    size="icon-sm"
                    variant="ghost"
                    onClick={() => removeHighlight(idx)}
                    type="button"
                    title="删除"
                  >
                    <Trash2 className="size-3.5" />
                  </Button>
                </div>
              );
            })}
          </div>
        </div>

        <div className="flex flex-wrap gap-1.5">
          {(["all", ...CATEGORIES, "excluded"] as FilterTab[]).map((tab) => {
            const active = filter === tab;
            const label =
              tab === "all"
                ? `全部 (${counts.all})`
                : tab === "excluded"
                  ? `已剔除 (${counts.excluded})`
                  : `${tab} (${counts[tab] || 0})`;
            return (
              <button
                key={tab}
                type="button"
                onClick={() => setFilter(tab)}
                className={`rounded-md border px-2.5 py-1 text-xs transition-all ${
                  active
                    ? "border-primary bg-primary font-semibold text-primary-foreground shadow-xs"
                    : "border-border bg-background font-medium text-muted-foreground hover:border-primary/40 hover:bg-accent/70 hover:text-foreground"
                }`}
              >
                {label}
              </button>
            );
          })}
        </div>

        <div className="space-y-2.5">
          {visibleItems.map(({ item, index }) => {
            const thumb =
              item.source.cover_url || item.source.media?.[0]?.url || "";
            const rawText =
              item.source.title || item.source.content || item.source.description || "";
            const timeText = item.source.timestamp
              ? new Date(item.source.timestamp * 1000).toLocaleString("zh-CN", {
                  hour12: false,
                })
              : "";

            return (
              <div
                key={`${item.source.dynamic_id}-${index}`}
                className={`rounded-lg border p-3 transition-all ${
                  item.excluded
                    ? "border-border/70 bg-muted/65 opacity-70"
                    : "border-border bg-card shadow-2xs hover:border-primary/35"
                }`}
              >
                <div className="flex gap-3">
                  {thumb ? (
                    <img
                      src={thumb}
                      alt=""
                      referrerPolicy="no-referrer"
                      className="size-16 shrink-0 rounded-md border border-border/60 object-cover"
                    />
                  ) : null}
                  <div className="min-w-0 flex-1 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted-foreground">
                      <div className="flex items-center gap-2">
                        <span>{timeText}</span>
                        {item.source.likes ? (
                          <Badge variant="outline">赞 {item.source.likes}</Badge>
                        ) : null}
                        {item.source.bvid ? (
                          <Badge variant="outline">视频</Badge>
                        ) : null}
                        {item.reasoning === "该动态分类失败" ? (
                          <Badge variant="destructive">分类失败</Badge>
                        ) : null}
                        {item.excluded && item.exclude_reason ? (
                          <Badge variant="destructive">{item.exclude_reason}</Badge>
                        ) : null}
                      </div>
                      <Button
                        size="sm"
                        variant="ghost"
                        type="button"
                        onClick={() =>
                          updateItem(index, {
                            excluded: !item.excluded,
                            exclude_reason: !item.excluded ? "人工剔除" : "",
                          })
                        }
                      >
                        {item.excluded ? (
                          <>
                            <Eye className="size-3.5" /> 恢复收录
                          </>
                        ) : (
                          <>
                            <EyeOff className="size-3.5" /> 剔除
                          </>
                        )}
                      </Button>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <Input
                        value={item.caption ?? ""}
                        onChange={(e) => updateItem(index, { caption: e.target.value })}
                        placeholder="周报附注（留空则不显示）"
                        className="h-8 text-xs"
                      />
                      {item.caption ? (
                        <Button
                          size="sm"
                          variant="ghost"
                          type="button"
                          className="h-8 shrink-0 px-2 text-xs text-muted-foreground"
                          onClick={() => updateItem(index, { caption: "" })}
                          title="清空附注"
                        >
                          清空
                        </Button>
                      ) : null}
                    </div>

                    {rawText ? (
                      <p className="line-clamp-2 text-xs text-muted-foreground">
                        原文：{rawText}
                      </p>
                    ) : null}

                    <div className="grid grid-cols-3 gap-2">
                      <Select
                        value={item.label}
                        onChange={(e) => updateItem(index, { label: e.target.value })}
                      >
                        {CATEGORIES.map((cat) => (
                          <option key={cat} value={cat}>
                            {cat}
                          </option>
                        ))}
                      </Select>

                      {item.label === "成员动态" ? (
                        <Select
                          value={item.member || "综合"}
                          onChange={(e) => updateItem(index, { member: e.target.value })}
                        >
                          {MEMBERS.map((m) => (
                            <option key={m} value={m}>
                              {m}
                            </option>
                          ))}
                        </Select>
                      ) : (
                        <Input
                          value={item.topic || ""}
                          onChange={(e) => updateItem(index, { topic: e.target.value })}
                          placeholder="事件主题标签（可选）"
                          className="h-8 text-xs"
                        />
                      )}

                      <div className="flex items-center justify-end text-[11px] text-muted-foreground">
                        {item.excluded ? (
                          <span>已剔除</span>
                        ) : (
                          <span className="flex items-center gap-1 font-medium text-success-fg">
                            <CheckCircle2 className="size-3" /> 将收录
                          </span>
                        )}
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
          {visibleItems.length === 0 ? (
            <div className="grid h-24 place-items-center text-xs text-muted-foreground">
              当前筛选下无动态条目
            </div>
          ) : null}
        </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
