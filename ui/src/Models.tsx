import { Channel } from "@tauri-apps/api/core";
import { useCallback, useEffect, useState } from "react";
import { commands, type DownloadProgress_Serialize as Download, type ModelsStatus_Serialize as Models } from "./bindings";
import { bytes } from "./format";

/** The model files' state, read again while a download runs or a model loads. */
export function useModels() {
  const [models, setModels] = useState<Models | null>(null);
  const [download, setDownload] = useState<Download | null>(null);
  const refresh = useCallback(() => commands.modelsStatus().then((m) => (setModels(m), setDownload((d) => d ?? m.download))).catch(() => {}), []);
  useEffect(() => {
    refresh();
  }, [refresh]);

  // A model that is loading becomes ready without any event, so ask again while one loads.
  const loading = models?.models.some((m) => m.state === "loading") ?? false;
  useEffect(() => {
    if (!loading) return;
    const timer = setInterval(refresh, 1500);
    return () => clearInterval(timer);
  }, [loading, refresh]);

  const start = useCallback(() => {
    const channel = new Channel<Download>();
    channel.onmessage = (p) => {
      setDownload(p);
      if (p.state !== "running") refresh();
    };
    setDownload({ state: "running", file: "", done_bytes: 0, total_bytes: 0, message: null });
    commands.downloadModels(channel).catch((e) => setDownload({ state: "failed", file: "", done_bytes: 0, total_bytes: 0, message: String(e) }));
  }, [refresh]);

  return { models, download, start, stop: () => commands.cancelDownload(), refresh };
}

export type ModelsState = ReturnType<typeof useModels>;

/** Shown where search would be while the model files are missing: what is needed, and the download. */
export function ModelDownload({ state, compact }: { state: ModelsState; compact?: boolean }) {
  const { models, download, start, stop } = state;
  if (!models || models.missing_bytes === 0) return null;
  const running = download?.state === "running";
  const percent = download && download.total_bytes ? Math.min(100, (100 * (download.done_bytes ?? 0)) / download.total_bytes) : 0;
  return (
    <div className={`rounded-lg border border-line bg-panel p-4 ${compact ? "" : "mx-auto mt-10 max-w-xl"}`}>
      <h2 className="text-base font-semibold">Search needs its models</h2>
      <p className="mt-1 text-soft">
        The models run on this PC; pictures and queries never leave it. They are downloaded once: {bytes(models.missing_bytes)} still to fetch for the {models.profile} profile. Search by text
        works as soon as its part has arrived.
      </p>
      {running && (
        <div className="mt-3">
          <div className="h-1.5 overflow-hidden rounded bg-ink/10" role="progressbar" aria-valuenow={Math.round(percent)} aria-valuemin={0} aria-valuemax={100}>
            <div className="h-full bg-accent" style={{ width: `${percent}%` }} />
          </div>
          <p className="mt-1 text-soft">
            {download.file || "Starting"} · {bytes(download.done_bytes)} of {bytes(download.total_bytes)}
          </p>
        </div>
      )}
      {download?.state === "failed" && <p className="selectable mt-2 text-bad">The download stopped: {download.message} What has arrived is kept.</p>}
      {download?.state === "cancelled" && <p className="mt-2 text-soft">Download stopped. It continues from where it was.</p>}
      <div className="mt-3">
        {running ? (
          <button onClick={stop} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
            Stop
          </button>
        ) : (
          <button onClick={start} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
            {download && download.state !== "done" ? "Continue the download" : `Download ${bytes(models.missing_bytes)}`}
          </button>
        )}
      </div>
    </div>
  );
}
