import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { commands, type DescribePlan, type FileError, type FolderStats, type Folder_Serialize as Folder, type HardwareInfo_Serialize as Hardware, type Progress_Serialize as Progress } from "./bindings";
import { active, bytes, count, skippedLabel, stagePercent, when } from "./format";
import { digits, rich, said, t } from "./i18n";
import IndexesPlace from "./IndexesPlace";
import { ModelDownload, type ModelsState } from "./Models";

type Props = {
  folders: Folder[];
  selected: string | null;
  progress: Record<string, Progress>;
  versions: Record<string, number>;
  onChanged: () => void;
  onSelect: (id: string) => void;
  onScan: (id: string, overLimit?: boolean) => void;
  onProblem: (message: string) => void;
  models: ModelsState;
  watching: boolean;
  onWatching: (on: boolean) => void;
  onIndexesMoved: () => void;
};

export const pickFolder = () => open({ directory: true, multiple: false, title: t("Choose a folder of pictures") });

export default function Folders(props: Props) {
  const { folders, onChanged, onScan, onProblem } = props;
  const [hardware, setHardware] = useState<Hardware | null>(null);
  useEffect(() => {
    commands.hardwareInfo().then(setHardware);
  }, []);

  const add = async () => {
    const path = await pickFolder();
    if (!path) return;
    try {
      const folder = await commands.addFolder(path);
      onChanged();
      onScan(folder.id);
    } catch (e) {
      onProblem(String(e));
    }
  };

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-4xl flex-col gap-4 p-6">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="text-xl font-semibold">{t("Folders")}</h1>
            <p className="text-soft">{t("Each folder has its own index. Pictures stay where they are; nothing leaves this PC.")}</p>
          </div>
          <button onClick={add} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
            {t("Add a folder")}
          </button>
        </div>
        <ModelDownload state={props.models} compact />
        <label className="flex cursor-pointer items-start gap-3">
          <input type="checkbox" className="mt-1 accent-accent" checked={props.watching} onChange={(e) => props.onWatching(e.target.checked)} />
          <span>
            <span className="font-semibold">{t("Keep the indexes up to date")}</span>
            <span className="block text-soft">
              {t("Each time Smriti opens it checks these folders for pictures added, changed or deleted while it was closed. While it is open it watches them, and scans one again a few seconds after pictures in it are added, changed, moved or deleted. Such a scan uses the models on this PC only; pictures go to an API only in a scan started here. Off: a folder is scanned when Scan now is pressed.")}
            </span>
          </span>
        </label>
        {folders.length === 0 && <p className="rounded-lg border border-dashed border-line p-8 text-center text-soft">{t("Add a folder of pictures to begin.")}</p>}
        {folders.map((f) => (
          <FolderCard key={f.id} folder={f} hardware={hardware} {...props} />
        ))}
        <IndexesPlace
          refresh={`${folders.map((f) => f.id).join()} ${Object.values(props.versions).join()}`}
          scanning={folders.some((f) => active(props.progress[f.id]))}
          onMoved={() => {
            onChanged();
            props.onIndexesMoved();
          }}
        />
      </div>
    </div>
  );
}

function FolderCard({ folder, hardware, selected, progress, versions, onChanged, onSelect, onScan, onProblem }: Props & { folder: Folder; hardware: Hardware | null }) {
  const p = progress[folder.id];
  const busy = active(p);
  const version = versions[folder.id] ?? 0;
  const [stats, setStats] = useState<FolderStats | null>(null);
  const [errors, setErrors] = useState<FileError[] | null>(null);
  const [confirming, setConfirming] = useState(false);
  const [removing, setRemoving] = useState(false);
  const [plan, setPlan] = useState<DescribePlan | null>(null);
  const [again, setAgain] = useState(false);
  const [tick, setTick] = useState(0);

  useEffect(() => {
    commands.folderStats(folder.id).then(setStats).catch(() => setStats(null));
    commands.describePlan(folder.id).then(setPlan).catch(() => setPlan(null));
    setErrors(null);
  }, [folder.id, version, tick]);

  const act = (job: Promise<unknown>) => job.then(onChanged).catch((e) => onProblem(String(e)));
  const relocate = async () => {
    const path = await pickFolder();
    if (path) act(commands.relocateFolder(folder.id, path));
  };

  const button = "rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40";
  const percent = p ? stagePercent(p).percent : 0;
  const stageText = (q: Progress) =>
    q.stage === "vectors"
      ? t("Preparing pictures for search by text: {done} of {total}. Search already covers the ones done.", { done: count(q.vectors_done), total: count(q.vectors_total) })
      : q.stage === "kinds"
        ? t("Sorting pictures into photos, screenshots, documents and graphics…")
        : q.stage === "events"
        ? t("Grouping pictures into events and similar shots…")
        : q.stage === "space"
        ? t("Building an embedding space from an API (Settings, Embedding spaces): {done} of {total} vectors.", { done: count(q.space_done), total: count(q.space_total) })
        : q.stage === "text"
        ? t("Describing each picture and reading the text in it: {done} of {total}. Search already works; this adds to it.", { done: count(q.text_done), total: count(q.text_total) })
        : t("Finding the objects in each picture, for search by image: {done} of {total}", { done: count(q.objects_done), total: count(q.objects_total) });
  const usd = (v: number | null) => digits(`$${(v ?? 0) < 0.01 ? (v ?? 0).toFixed(4) : (v ?? 0).toFixed(2)}`);
  const waiting = plan && plan.enabled && plan.pending > 0 && !busy && !folder.missing ? plan : null;
  const over = (plan?.estimate_usd ?? 0) > (plan?.limit_usd ?? 0);

  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-base font-semibold">
            {folder.display_name}
            {selected === folder.id && <span className="ml-2 rounded bg-accent/15 px-1.5 py-0.5 text-xs font-medium text-accent">{t("shown in the gallery")}</span>}
          </h2>
          <p className="selectable truncate text-soft" title={folder.path}>
            {folder.path}
          </p>
        </div>
        <button className={button} onClick={() => onSelect(folder.id)}>
          {t("Open")}
        </button>
      </div>

      {folder.missing ? (
        <p className="mt-3 text-warn">{t("This folder is not there right now. Reconnect its drive, or use Relocate if it moved. Its index is kept.")}</p>
      ) : (
        stats && (
          <p className="mt-3 text-soft">
            {rich("{n} pictures in {files} files", { n: <b className="font-semibold text-ink">{count(stats.assets)}</b>, files: count(stats.files) })}
            {stats.aliases > 0 && <> · {t("{n} near-duplicates", { n: count(stats.aliases) })}</>}
            {stats.to_embed > 0 && <> · {stats.embedded >= stats.to_embed ? t("all searchable") : t("{n} searchable", { n: count(stats.embedded) })}{stats.with_objects < stats.to_embed ? t(", objects in {n}", { n: count(stats.with_objects) }) : ""}{stats.described > 0 ? (stats.described >= stats.to_describe ? t(", all described") : t(", {n} described", { n: count(stats.described) })) : ""}</>} · {t("index {size}", { size: bytes(stats.index_bytes) })} · {t("last scanned {when}", { when: when(folder.last_indexed_at) })}
          </p>
        )
      )}

      {stats?.skipped.map((s) => (
        <p key={s.kind} className="mt-1 text-soft">
          {t(s.count === 1 ? "{n} {kind} file was not read." : "{n} {kind} files were not read.", { n: count(s.count), kind: t(skippedLabel[s.kind] ?? s.kind) })}
          {s.kind === "heic" && hardware?.heic_hint ? ` ${said(hardware.heic_hint)}` : s.kind !== "heic" ? t(" This format is not supported yet.") : ""}
        </p>
      ))}

      {p && p.state !== "idle" && (
        <div className="mt-3">
          <div className="h-1.5 overflow-hidden rounded bg-ink/10" role="progressbar" aria-valuenow={Math.round(percent)} aria-valuemin={0} aria-valuemax={100}>
            {/* While the folder is still being walked the total is unknown, so the bar only pulses. */}
            <div className={`h-full ${p.state === "failed" ? "bg-bad" : "bg-accent"} ${p.scanning && busy ? "animate-pulse opacity-50" : ""}`} style={{ width: `${(busy || p.state === "cancelled") && !p.scanning ? percent : 100}%` }} />
          </div>
          <p className="mt-1 text-soft">
            {p.state === "running" && p.stage !== "catalogue" && stageText(p)}
            {p.state === "running" && p.stage === "catalogue" && (p.scanning ? t("Looking for pictures… {found} found, {done} done", { found: count(p.found), done: count(p.done) }) : t("{done} of {found}", { done: count(p.done), found: count(p.found) }))}
            {p.state === "paused" && (p.scanning ? t("Paused. {found} found so far, {done} done", { found: count(p.found), done: count(p.done) }) : t("Paused at {done} of {found}", { done: count(p.done), found: count(p.found) }))}
            {p.state === "cancelled" && t("Stopped at {done} of {found}. The next scan continues from here.", { done: count(p.done), found: count(p.found) })}
            {p.state === "done" && t(p.errors ? "Scan finished: {added} new, {linked} moved or copied, {unchanged} unchanged, {errors} could not be read." : "Scan finished: {added} new, {linked} moved or copied, {unchanged} unchanged.", { added: count(p.added), linked: count(p.linked), unchanged: count(p.unchanged), errors: count(p.errors) })}
            {p.state === "failed" && <span className="selectable text-bad">{t("The scan stopped: {message}", { message: said(p.message) })}</span>}
          </p>
        </div>
      )}

      {waiting && waiting.local && (
        <p className={`mt-2 ${waiting.ready ? "text-soft" : "text-warn"}`}>
          {t(waiting.pending === 1 ? "{n} picture has no description yet." : "{n} pictures have no description yet.", { n: count(waiting.pending) })}{" "}
          {waiting.ready ? t("Scan now writes them, on this PC.") : t("The describing models are not downloaded yet: see Settings, Models.")}
        </p>
      )}
      {waiting && !waiting.local && (
        <div className="mt-3 rounded-md border border-line p-3">
          <p>
            {rich(waiting.pending === 1 ? "{n} picture is waiting to be described by {engine}. A small copy of each picture is sent to that API, once. Estimated cost {cost}" : "{n} pictures are waiting to be described by {engine}. A small copy of each picture is sent to that API, once. Estimated cost {cost}", {
              n: count(waiting.pending),
              engine: <b className="font-semibold">{waiting.engine}</b>,
              cost: <b className="font-semibold">{usd(waiting.estimate_usd)}</b>,
            })}
            {over ? t(", which is over the spending limit of {limit} set in Settings", { limit: usd(waiting.limit_usd) }) : ""}
            {t(".")}
          </p>
          {waiting.retention && <p className="mt-1 text-soft">{said(waiting.retention)}</p>}
          {!waiting.ready && <p className="mt-1 text-warn">{t("No key is saved for this API: see Settings, API keys.")}</p>}
          <div className="mt-2 flex flex-wrap gap-2">
            <button className={`${button} ${waiting.ready ? "border-accent text-accent" : ""}`} disabled={!waiting.ready} onClick={() => act(commands.confirmSending(folder.id, true).then(() => onScan(folder.id, over)))}>
              {t(waiting.confirmed ? (over ? "Describe, over the limit" : "Describe now") : over ? "Send and describe, over the limit" : "Send and describe")}
            </button>
            {waiting.confirmed && (
              <button className={button} onClick={() => act(commands.confirmSending(folder.id, false).then(() => setTick((t) => t + 1)))}>
                {t("Do not send this folder")}
              </button>
            )}
          </div>
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {busy ? (
          <>
            <button className={button} onClick={() => commands.pauseIndexing(folder.id, p?.state !== "paused")}>
              {t(p?.state === "paused" ? "Resume" : "Pause")}
            </button>
            <button className={button} onClick={() => commands.cancelIndexing(folder.id)}>
              {t("Stop")}
            </button>
          </>
        ) : (
          <button className={button} disabled={folder.missing} onClick={() => onScan(folder.id)}>
            {t("Scan now")}
          </button>
        )}
        <button className={button} disabled={busy} onClick={relocate}>
          {t("Relocate…")}
        </button>
        {stats && stats.errors > 0 && (
          <button className={button} onClick={() => (errors ? setErrors(null) : commands.folderErrors(folder.id).then(setErrors))}>
            {t(errors ? (stats.errors === 1 ? "Hide {n} unreadable file" : "Hide {n} unreadable files") : stats.errors === 1 ? "Show {n} unreadable file" : "Show {n} unreadable files", { n: count(stats.errors) })}
          </button>
        )}
        {plan?.enabled && stats && stats.described > 0 && !busy && !again && (
          <button className={button} onClick={() => setAgain(true)}>
            {t("Describe again…")}
          </button>
        )}
        {again && (
          <span className="flex items-center gap-2">
            {t("Forget this folder's descriptions and write them again with {engine}?", { engine: plan?.engine })}
            <button
              className={button}
              onClick={() => {
                setAgain(false);
                act(
                  commands.redescribeFolder(folder.id).then(() => {
                    setTick((t) => t + 1);
                    if (plan?.local) onScan(folder.id);
                  }),
                );
              }}
            >
              {t("Describe again")}
            </button>
            <button className={button} onClick={() => setAgain(false)}>
              {t("Keep")}
            </button>
          </span>
        )}
        <div className="flex-1" />
        {confirming ? (
          <span className="flex items-center gap-2">
            {t("Delete this folder's index? The pictures are not touched.")}
            <button
              className={`${button} border-bad text-bad`}
              disabled={removing}
              onClick={() => {
                setRemoving(true);
                act(commands.removeFolder(folder.id)).finally(() => setRemoving(false));
              }}
            >
              {t(removing ? "Removing…" : "Remove")}
            </button>
            <button className={button} onClick={() => setConfirming(false)}>
              {t("Keep")}
            </button>
          </span>
        ) : (
          <button className={button} disabled={busy} onClick={() => setConfirming(true)}>
            {t("Remove…")}
          </button>
        )}
      </div>

      {errors && (
        <ul className="selectable mt-3 max-h-48 overflow-y-auto rounded border border-line p-2 text-soft">
          {errors.map((e) => (
            <li key={e.rel_path} className="py-0.5">
              <span className="text-ink">{e.rel_path}</span>: {said(e.message)}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
