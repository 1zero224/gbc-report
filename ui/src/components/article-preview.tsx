import { useMemo } from "react";

import type {
  ReviewDynamicItem,
  ReviewDynamicSource,
  ReviewReportData,
} from "@/types";

const CATEGORY_ORDER = [
  "本周日程",
  "刺团情报",
  "动画情报",
  "周边情报",
  "成员动态",
  "其它",
] as const;

const MEMBER_ORDER = ["综合", "理名", "夕莉", "朱李", "美怜", "凪都"] as const;

type PreviewEntry = {
  key: string;
  caption: string;
  isVideo: boolean;
  title: string;
  content: string;
  author: string;
  url: string;
  images: string[];
  durationText: string;
  topic: string;
  member: string;
  importance: number;
  likes: number;
  timestamp: number;
  dayStr: string;
};

type TopicGroup = {
  topic: string;
  entries: PreviewEntry[];
};

type DayGroup = {
  label: string;
  entries: PreviewEntry[];
};

type MemberGroup = {
  member: string;
  dayGroups: DayGroup[];
};

type PreviewCategory = {
  name: string;
  memberGroups?: MemberGroup[];
  topicGroups?: TopicGroup[];
};

function resolveDisplaySource(
  source: ReviewDynamicSource,
  includedIds: Set<string>,
): ReviewDynamicSource {
  if (source.dynamic_type === 1 && source.origin) {
    const originId = source.origin.dynamic_id || "";
    if (!originId || !includedIds.has(originId)) {
      return source.origin;
    }
  }
  return source;
}

function buildLink(source: ReviewDynamicSource): string {
  if (source.external_url) return source.external_url;
  if (source.dynamic_type === 8 && source.bvid) {
    return `https://www.bilibili.com/video/${source.bvid}`;
  }
  return `https://www.bilibili.com/opus/${source.dynamic_id}`;
}

function extractImages(source: ReviewDynamicSource): string[] {
  const urls: string[] = [];
  if (Array.isArray(source.media)) {
    for (const m of source.media) {
      if (m?.url) urls.push(m.url);
    }
  }
  if (urls.length === 0 && source.cover_url) {
    urls.push(source.cover_url);
  }
  return urls;
}

function formatDuration(seconds?: number): string {
  if (!seconds || seconds <= 0) return "";
  const total = Math.floor(seconds);
  const m = Math.floor(total / 60);
  const s = total % 60;
  return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`;
}

function formatDay(ts: number): string {
  if (!ts || ts <= 0) return "";
  const d = new Date(ts * 1000);
  const y = d.getFullYear();
  const m = String(d.getMonth() + 1).padStart(2, "0");
  const day = String(d.getDate()).padStart(2, "0");
  return `${y}-${m}-${day}`;
}

function buildTopicGroups(
  entries: PreviewEntry[],
  groupByTopic: boolean,
): TopicGroup[] {
  if (!groupByTopic || entries.length < 2) {
    return entries.length > 0 ? [{ topic: "", entries }] : [];
  }
  const counts = new Map<string, number>();
  for (const e of entries) {
    if (e.topic) {
      counts.set(e.topic, (counts.get(e.topic) || 0) + 1);
    }
  }
  const multiTopics = new Set(
    Array.from(counts.entries())
      .filter(([, c]) => c >= 2)
      .map(([t]) => t),
  );
  if (multiTopics.size === 0) {
    return [{ topic: "", entries }];
  }

  const buckets = new Map<string, PreviewEntry[]>();
  const groups: TopicGroup[] = [];
  const ungrouped: PreviewEntry[] = [];

  for (const e of entries) {
    if (e.topic && multiTopics.has(e.topic)) {
      let bucket = buckets.get(e.topic);
      if (!bucket) {
        bucket = [];
        buckets.set(e.topic, bucket);
        groups.push({ topic: e.topic, entries: bucket });
      }
      bucket.push(e);
    } else {
      ungrouped.push(e);
    }
  }

  const ordered: TopicGroup[] = [];
  if (ungrouped.length > 0) {
    ordered.push({ topic: "", entries: ungrouped });
  }
  ordered.push(...groups);
  return ordered;
}

function buildMemberDayGroups(entries: PreviewEntry[]): DayGroup[] {
  const dayCounts = new Map<string, number>();
  for (const e of entries) {
    if (e.dayStr) {
      dayCounts.set(e.dayStr, (dayCounts.get(e.dayStr) || 0) + 1);
    }
  }
  const burstDays = new Set(
    Array.from(dayCounts.entries())
      .filter(([, c]) => c >= 3)
      .map(([d]) => d),
  );
  if (burstDays.size === 0) {
    return [{ label: "", entries }];
  }

  const highlights: PreviewEntry[] = [];
  const byDay = new Map<string, PreviewEntry[]>();
  for (const e of entries) {
    if (e.dayStr && burstDays.has(e.dayStr) && e.importance < 3) {
      const list = byDay.get(e.dayStr) || [];
      list.push(e);
      byDay.set(e.dayStr, list);
    } else {
      highlights.push(e);
    }
  }

  const groups: DayGroup[] = [];
  if (highlights.length > 0) {
    groups.push({ label: "", entries: highlights });
  }
  const sortedDays = Array.from(byDay.keys()).sort((a, b) => b.localeCompare(a));
  for (const day of sortedDays) {
    const items = byDay.get(day) || [];
    groups.push({
      label: `${day} 动态合集（共 ${items.length} 条）`,
      entries: items,
    });
  }
  return groups;
}

function buildMemberGroups(
  entries: PreviewEntry[],
  sortAndGroup: boolean,
): MemberGroup[] {
  const grouped = new Map<string, PreviewEntry[]>();
  for (const e of entries) {
    const m = e.member || "综合";
    const list = grouped.get(m) || [];
    list.push(e);
    grouped.set(m, list);
  }

  const result: MemberGroup[] = [];
  for (const m of MEMBER_ORDER) {
    const list = grouped.get(m);
    if (!list || list.length === 0) continue;
    const sorted = [...list];
    if (sortAndGroup) {
      sorted.sort((a, b) => {
        if (b.importance !== a.importance) return b.importance - a.importance;
        if (b.likes !== a.likes) return b.likes - a.likes;
        return b.timestamp - a.timestamp;
      });
    }
    result.push({
      member: m,
      dayGroups: sortAndGroup
        ? buildMemberDayGroups(sorted)
        : [{ label: "", entries: sorted }],
    });
  }
  return result;
}

function buildPreviewCategories(report: ReviewReportData): PreviewCategory[] {
  const active: ReviewDynamicItem[] = report.dynamics.filter((d) => !d.excluded);
  const includedIds = new Set(
    active.map((d) => d.source.dynamic_id).filter(Boolean),
  );
  const seenDisplayIds = new Set<string>();
  const byCategory = new Map<string, PreviewEntry[]>();
  for (const cat of CATEGORY_ORDER) {
    byCategory.set(cat, []);
  }

  for (let i = 0; i < active.length; i += 1) {
    const item = active[i];
    const displaySource = resolveDisplaySource(item.source, includedIds);
    const displayId = displaySource.dynamic_id || "";
    if (displayId) {
      if (seenDisplayIds.has(displayId)) continue;
      seenDisplayIds.add(displayId);
    }

    const isVideo = displaySource.dynamic_type === 8;
    const images = extractImages(displaySource);
    const content =
      displaySource.content ||
      displaySource.title ||
      displaySource.description ||
      "";
    const entry: PreviewEntry = {
      key: `${displayId || i}-${i}`,
      caption: (item.caption || "").trim(),
      isVideo,
      title: displaySource.title || content,
      content,
      author: displaySource.user?.uname || "",
      url: buildLink(displaySource),
      images,
      durationText: isVideo ? formatDuration(displaySource.duration) : "",
      topic: (item.topic || "").trim(),
      member: item.label === "成员动态" ? item.member || "综合" : "",
      importance: item.importance || 2,
      likes: item.source.likes || 0,
      timestamp: item.source.timestamp || 0,
      dayStr: formatDay(item.source.timestamp || 0),
    };

    const bucket = byCategory.get(item.label);
    if (bucket) bucket.push(entry);
  }

  const categories: PreviewCategory[] = [];
  for (const catName of CATEGORY_ORDER) {
    const items = byCategory.get(catName) || [];
    if (items.length === 0) continue;
    if (catName === "成员动态") {
      categories.push({
        name: catName,
        memberGroups: buildMemberGroups(items, report.group_by_topic),
      });
    } else {
      categories.push({
        name: catName,
        topicGroups: buildTopicGroups(items, report.group_by_topic),
      });
    }
  }
  return categories;
}

function BiliEntryCard({
  entry,
  showCaption,
}: {
  entry: PreviewEntry;
  showCaption: boolean;
}) {
  return (
    <div>
      {showCaption && entry.caption ? (
        <p className="mb-1.5 mt-3.5 text-[15px] leading-[1.75] text-[#18191c]">
          {entry.caption}
        </p>
      ) : null}

      {entry.isVideo ? (
        <a
          href={entry.url}
          target="_blank"
          rel="noopener noreferrer"
          className="my-2.5 flex items-stretch gap-3.5 rounded-lg border border-[#e3e5e7] bg-[#f6f7f8] p-3 text-inherit no-underline transition-colors hover:border-[#d0d4d9] hover:bg-[#f1f2f3]"
        >
          <div className="relative h-[96px] w-[170px] shrink-0 overflow-hidden rounded-md bg-[#e7e9ec]">
            {entry.images[0] ? (
              <img
                src={entry.images[0]}
                alt=""
                loading="lazy"
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />
            ) : null}
            <span
              aria-hidden="true"
              className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full bg-black/50"
            >
              <span className="ml-0.5 block border-y-[5px] border-l-[9px] border-r-0 border-y-transparent border-l-white" />
            </span>
            {entry.durationText ? (
              <span className="absolute bottom-1.5 right-1.5 rounded bg-black/65 px-1.5 py-0.5 text-[11px] leading-none text-white">
                {entry.durationText}
              </span>
            ) : null}
          </div>
          <div className="flex min-w-0 flex-1 flex-col justify-between">
            <div className="line-clamp-2 text-[15px] font-semibold leading-[1.45] text-[#18191c]">
              {entry.title}
            </div>
            <div className="mt-2 flex items-center gap-2 text-xs text-[#9499a0]">
              <span className="rounded bg-[#fff0f4] px-1.5 py-0.5 text-[11px] leading-none text-[#fb7299]">
                视频
              </span>
              <span className="truncate">{entry.author}</span>
            </div>
          </div>
        </a>
      ) : (
        <a
          href={entry.url}
          target="_blank"
          rel="noopener noreferrer"
          className="my-2.5 flex items-start justify-between gap-3.5 rounded-lg border border-[#e3e5e7] bg-[#f6f7f8] px-3.5 py-3 text-inherit no-underline transition-colors hover:border-[#d0d4d9] hover:bg-[#f1f2f3]"
        >
          <div className="min-w-0 flex-1">
            <div className="mb-1.5 flex items-center gap-1.5 text-xs text-[#61666d]">
              <span className="rounded bg-[#e8f7ff] px-1.5 py-0.5 text-[11px] leading-none text-[#00aeec]">
                动态
              </span>
              <span className="truncate">{entry.author}的动态</span>
            </div>
            {entry.content ? (
              <div className="line-clamp-3 whitespace-pre-wrap break-words text-sm leading-[1.65] text-[#18191c]">
                {entry.content}
              </div>
            ) : null}
          </div>
          {entry.images[0] ? (
            <div className="relative h-[80px] w-[80px] shrink-0 overflow-hidden rounded-md bg-[#e7e9ec]">
              <img
                src={entry.images[0]}
                alt=""
                loading="lazy"
                referrerPolicy="no-referrer"
                className="h-full w-full object-cover"
              />
              {entry.images.length > 1 ? (
                <span className="absolute bottom-1 right-1 rounded bg-black/60 px-1 py-0.5 text-[10px] leading-none text-white">
                  共{entry.images.length}图
                </span>
              ) : null}
            </div>
          ) : null}
        </a>
      )}
    </div>
  );
}

export function ArticlePreview({ report }: { report: ReviewReportData }) {
  const categories = useMemo(() => buildPreviewCategories(report), [report]);
  const highlights = useMemo(
    () => report.highlights.map((h) => h.trim()).filter(Boolean),
    [report.highlights],
  );

  return (
    <div className="rounded-lg bg-[#f6f7f8] p-5">
      <article className="mx-auto max-w-[700px] rounded-lg border border-[#e3e5e7] bg-white px-9 py-8 text-[#18191c] shadow-xs">
        <h1 className="mb-2.5 text-[26px] font-bold leading-[1.4] text-[#18191c]">
          {report.issue_title || "刺刺周报"}
        </h1>
        <div className="mb-6 flex items-center gap-3 border-b border-[#e3e5e7] pb-4 text-xs text-[#9499a0]">
          <span className="rounded bg-[#e8f7ff] px-2 py-0.5 text-[11px] text-[#00aeec]">
            B站专栏实时预览
          </span>
          <span>编辑修改后即时同步，点击卡片可跳转原动态/视频</span>
        </div>

        <p className="my-2.5 text-[15px] leading-[1.85]">
          刺刺们好，欢迎收看本期刺刺周报！
        </p>
        <p className="my-2.5 text-[15px] leading-[1.85]">本期您将看到：</p>

        {highlights.map((h, idx) => (
          <p
            key={`${h}-${idx}`}
            className="my-2.5 text-center text-[15px] leading-[1.9] text-[#18191c]"
          >
            {h}
          </p>
        ))}

        <p className="my-2.5 text-[15px] leading-[1.85]">话不多说，请看正文！</p>

        <hr className="my-6 border-0 border-t border-[#e3e5e7]" />

        {categories.map((cat) => (
          <section key={cat.name}>
            <h2 className="mb-4 mt-6 text-center text-[19px] font-bold text-[#18191c]">
              {cat.name}
            </h2>

            {cat.memberGroups
              ? cat.memberGroups.map((mg) => (
                  <div key={mg.member}>
                    <h3 className="mb-3 mt-5 text-center text-[16px] font-semibold text-[#18191c]">
                      {mg.member}
                    </h3>
                    {mg.dayGroups.map((dg, dgIdx) => (
                      <div key={`${mg.member}-${dgIdx}`}>
                        {dg.label ? (
                          <p className="mb-2.5 mt-4 text-center text-sm font-semibold text-[#61666d]">
                            {dg.label}
                          </p>
                        ) : null}
                        {dg.entries.map((entry) => (
                          <BiliEntryCard
                            key={entry.key}
                            entry={entry}
                            showCaption={report.show_item_summary}
                          />
                        ))}
                      </div>
                    ))}
                  </div>
                ))
              : cat.topicGroups?.map((tg, tgIdx) => (
                  <div key={`${cat.name}-${tg.topic || tgIdx}`}>
                    {tg.topic ? (
                      <h3 className="mb-3 mt-5 text-center text-[16px] font-semibold text-[#18191c]">
                        {tg.topic}
                      </h3>
                    ) : null}
                    {tg.entries.map((entry) => (
                      <BiliEntryCard
                        key={entry.key}
                        entry={entry}
                        showCaption={report.show_item_summary}
                      />
                    ))}
                  </div>
                ))}

            <hr className="my-6 border-0 border-t border-[#e3e5e7]" />
          </section>
        ))}

        <div className="mt-6 text-[15px] leading-[1.85] text-[#18191c]">
          <p>技术支持：Cloudwish</p>
          <p>审核：{report.reviewer}</p>
        </div>
      </article>
    </div>
  );
}
