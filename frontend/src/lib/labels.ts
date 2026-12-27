import type { AlertLevel, EventKind, ReviewState } from "./types";

export interface StatusPresentation {
  label: string;
  description: string;
  badgeClass: string;
  barClass: string;
}

const ALERT_PRESENTATIONS: Record<AlertLevel, StatusPresentation> = {
  NORMAL: {
    label: "Đang giám sát bình thường",
    description: "Chưa phát hiện dấu hiệu bất thường tại khu vực theo dõi.",
    badgeClass:
      "bg-emerald-900/10 text-emerald-800 border-emerald-700/20 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/25",
    barClass:
      "bg-emerald-50/80 border-emerald-700/20 text-emerald-900 dark:bg-emerald-950/30 dark:border-emerald-500/30 dark:text-emerald-200",
  },
  YELLOW_WATCH: {
    label: "Đang theo dõi tương tác",
    description: "Ghi nhận chuyển động gần nhau, hệ thống đang quan sát thêm.",
    badgeClass:
      "bg-amber-900/10 text-amber-800 border-amber-700/25 dark:bg-amber-500/15 dark:text-amber-300 dark:border-amber-400/25",
    barClass:
      "bg-amber-50/80 border-amber-700/25 text-amber-950 dark:bg-amber-950/30 dark:border-amber-500/30 dark:text-amber-200",
  },
  YELLOW_REVIEW: {
    label: "Cần chú ý",
    description: "Có dấu hiệu xô xát hoặc va chạm, giáo viên nên kiểm tra lại.",
    badgeClass:
      "bg-amber-900/15 text-amber-900 border-amber-700/30 dark:bg-amber-500/20 dark:text-amber-200 dark:border-amber-400/35",
    barClass:
      "bg-amber-100/80 border-amber-700/35 text-amber-950 dark:bg-amber-950/45 dark:border-amber-500/40 dark:text-amber-100",
  },
  RED_CONFIRMED: {
    label: "Cần xác minh ngay",
    description: "Phát hiện tình huống nguy cơ cao, cần giáo viên kiểm tra trực tiếp.",
    badgeClass:
      "bg-rose-900/15 text-rose-900 border-rose-700/35 dark:bg-rose-500/20 dark:text-rose-200 dark:border-rose-400/40",
    barClass:
      "bg-rose-100/85 border-rose-700/40 text-rose-950 dark:bg-rose-950/50 dark:border-rose-500/45 dark:text-rose-100",
  },
  PLAY_VETOED: {
    label: "Đang giám sát",
    description: "Tương tác vừa qua giống đùa giỡn bình thường.",
    badgeClass:
      "bg-stone-900/10 text-stone-700 border-stone-600/20 dark:bg-stone-500/15 dark:text-stone-300 dark:border-stone-500/30",
    barClass:
      "bg-cream-surface border-cream-border text-cream-ink dark:bg-graphite-surface dark:border-graphite-border dark:text-graphite-ink",
  },
};

export function getAlertPresentation(level?: AlertLevel | null): StatusPresentation {
  if (!level) return ALERT_PRESENTATIONS.NORMAL;
  return ALERT_PRESENTATIONS[level] ?? ALERT_PRESENTATIONS.NORMAL;
}

export function isAlertNotifiable(level?: AlertLevel | null): boolean {
  return level === "YELLOW_REVIEW" || level === "RED_CONFIRMED";
}

export function isAlertUrgent(level?: AlertLevel | null): boolean {
  return level === "RED_CONFIRMED";
}

export function getEventKindLabel(kind: EventKind): string {
  switch (kind) {
    case "fight":
      return "Xô xát / ẩu đả";
    case "bullying_corner":
      return "Dồn góc / bắt nạt";
    case "fall":
      return "Té ngã cần hỗ trợ";
    case "tamper":
      return "Bất thường tín hiệu";
    default:
      return "Cần kiểm tra";
  }
}

export function getReviewStateLabel(state: ReviewState, eventKind?: EventKind): string {
  switch (state) {
    case "pending":
      return "Chờ xác minh";
    case "confirmed_violence":
      if (eventKind === "fall") return "Đã xác nhận té ngã";
      if (eventKind === "bullying_corner") return "Đã xác nhận bắt nạt";
      return "Đã xác nhận bạo lực";
    case "playful":
      return "Đùa giỡn";
    case "false_positive":
      return "Báo nhầm";
    case "acknowledged":
      return "Đã tiếp nhận";
    default:
      return "Chờ xác minh";
  }
}

export function getReviewBadgeClass(state: ReviewState): string {
  switch (state) {
    case "confirmed_violence":
      return "bg-rose-900/15 text-rose-900 border-rose-700/35 dark:bg-rose-500/20 dark:text-rose-200 dark:border-rose-400/40";
    case "playful":
      return "bg-sky-900/10 text-sky-900 border-sky-700/25 dark:bg-sky-500/15 dark:text-sky-200 dark:border-sky-400/30";
    case "false_positive":
      return "bg-stone-900/10 text-stone-700 border-stone-600/25 dark:bg-stone-500/15 dark:text-stone-300 dark:border-stone-500/30";
    case "acknowledged":
      return "bg-emerald-900/10 text-emerald-800 border-emerald-700/25 dark:bg-emerald-500/15 dark:text-emerald-300 dark:border-emerald-400/30";
    default:
      return "bg-amber-900/10 text-amber-900 border-amber-700/25 dark:bg-amber-500/15 dark:text-amber-200 dark:border-amber-400/30";
  }
}

export function getConfirmButtonLabel(eventKind?: EventKind): string {
  if (eventKind === "fall") return "Xác nhận té ngã";
  if (eventKind === "bullying_corner") return "Xác nhận bắt nạt";
  return "Xác nhận bạo lực";
}

export function getSampleCategoryLabel(category: string): string {
  const c = category.toLowerCase();
  if (c.includes("upload")) return "Video tải lên";
  if (c.includes("fall")) return "Té ngã";
  if (c.includes("play") || c.includes("non")) return "Đùa giỡn";
  if (c.includes("fight")) return "Xô xát";
  return "Tình huống mẫu";
}

export function formatVietnamTime(iso: string): string {
  try {
    const dt = new Date(iso);
    return dt.toLocaleString("vi-VN", {
      hour12: false,
      day: "2-digit",
      month: "2-digit",
      year: "numeric",
      hour: "2-digit",
      minute: "2-digit",
      second: "2-digit",
    });
  } catch {
    return iso;
  }
}

export const FILTER_LEVEL_OPTIONS: ReadonlyArray<{ value: "" | AlertLevel; label: string }> = [
  { value: "", label: "Tất cả sự kiện" },
  { value: "RED_CONFIRMED", label: "Cần xác minh ngay" },
  { value: "YELLOW_REVIEW", label: "Cần chú ý" },
];
