import type { Progress } from "./bindings";
import { digits, language, t } from "./i18n";

const locale = () => (language() === "bn" ? "bn-BD" : "en-GB");

export function bytes(n: number | null): string {
  const v = n ?? 0;
  if (v >= 1e9) return digits(`${(v / 1e9).toFixed(1)} GB`);
  if (v >= 1e6) return digits(`${(v / 1e6).toFixed(0)} MB`);
  return digits(`${Math.max(1, Math.round(v / 1e3))} KB`);
}

export const count = (n: number) => digits(n.toLocaleString("en-US"));

/** EXIF times are stored as if the camera's clock were UTC, so they are shown in UTC. */
export function day(seconds: number | null): string {
  if (seconds == null) return "";
  return new Date(seconds * 1000).toLocaleDateString(locale(), { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
}

export function when(seconds: number | null): string {
  if (seconds == null) return t("never");
  return new Date(seconds * 1000).toLocaleString(locale(), { day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit", hour12: false });
}

// Per folder: the stage its run was last seen in, and how much of that stage was already
// done when it began (the pictures indexed by earlier runs).
const stageStart = new Map<string, { stage: string; base: number }>();

/** How far the stage a run is in has come, 0 to 100, counting only what this run has to do:
 * pictures an earlier run finished are left out, so a scan that adds 2 pictures to 14
 * starts at 0 and not at 88. `known` is false while the folder is still being read for
 * pictures, when the total is not known yet. */
export function stagePercent(p: Progress): { percent: number; known: boolean } {
  const [done, total] =
    p.stage === "vectors" ? [p.vectors_done, p.vectors_total] : p.stage === "objects" ? [p.objects_done, p.objects_total] : p.stage === "text" ? [p.text_done, p.text_total] : p.stage === "space" ? [p.space_done, p.space_total] : [p.done, p.found];
  let base: number;
  if (p.stage === "catalogue") {
    // Pictures found unchanged are counted done at once.
    base = Math.min(p.unchanged, done);
  } else {
    const seen = stageStart.get(p.folder_id);
    if (!seen || seen.stage !== p.stage || done < seen.base) stageStart.set(p.folder_id, { stage: p.stage, base: done });
    base = stageStart.get(p.folder_id)!.base;
  }
  const [did, todo] = [done - base, total - base];
  return { percent: todo > 0 ? Math.min(100, (100 * did) / todo) : total > 0 ? 100 : 0, known: !p.scanning && total > 0 };
}

export const active = (p: Progress | undefined) => p?.state === "running" || p?.state === "paused";

export const skippedLabel: Record<string, string> = { raw: "camera RAW", video: "video", heic: "HEIC" };
