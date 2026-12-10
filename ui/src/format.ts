import type { Progress } from "./bindings";

export function bytes(n: number | null): string {
  const v = n ?? 0;
  if (v >= 1e9) return `${(v / 1e9).toFixed(1)} GB`;
  if (v >= 1e6) return `${(v / 1e6).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(v / 1e3))} KB`;
}

export const count = (n: number) => n.toLocaleString("en-US");

/** EXIF times are stored as if the camera's clock were UTC, so they are shown in UTC. */
export function day(seconds: number | null): string {
  if (seconds == null) return "";
  return new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

export function when(seconds: number | null): string {
  if (seconds == null) return "never";
  return new Date(seconds * 1000).toLocaleString("en-GB", { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit" });
}

/** How far the stage a run is in has come, 0 to 100, and whether that is known: while the
 * folder is still being read for pictures, the total is not. */
export function stagePercent(p: Progress): { percent: number; known: boolean } {
  const [done, total] =
    p.stage === "vectors" ? [p.vectors_done, p.vectors_total] : p.stage === "objects" ? [p.objects_done, p.objects_total] : p.stage === "text" ? [p.text_done, p.text_total] : p.stage === "space" ? [p.space_done, p.space_total] : [p.done, p.found];
  return { percent: total > 0 ? Math.min(100, (100 * done) / total) : 0, known: !p.scanning && total > 0 };
}

export const active = (p: Progress | undefined) => p?.state === "running" || p?.state === "paused";

export const skippedLabel: Record<string, string> = { raw: "camera RAW", video: "video", heic: "HEIC" };
