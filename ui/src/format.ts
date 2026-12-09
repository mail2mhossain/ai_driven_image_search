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

export const active = (p: Progress | undefined) => p?.state === "running" || p?.state === "paused";

export const skippedLabel: Record<string, string> = { raw: "camera RAW", video: "video", heic: "HEIC" };
