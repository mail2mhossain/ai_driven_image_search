import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { commands, type DescribePlan, type FileError, type FolderStats, type Folder_Serialize as Folder, type HardwareInfo_Serialize as Hardware, type Progress_Serialize as Progress } from "./bindings";
import { active, bytes, count, skippedLabel, when } from "./format";
import IndexesPlace from "./IndexesPlace";

type Props = {
  folders: Folder[];
  selected: string | null;
  progress: Record<string, Progress>;
  versions: Record<string, number>;
  onChanged: () => void;
  onSelect: (id: string) => void;
  onScan: (id: string, overLimit?: boolean) => void;
  onProblem: (message: string) => void;
  watching: boolean;
  onWatching: (on: boolean) => void;
};

const pickFolder = () => open({ directory: true, multiple: false, title: "Choose a folder of pictures" });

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
            <h1 className="text-xl font-semibold">Folders</h1>
            <p className="text-soft">Each folder has its own index. Pictures stay where they are; nothing leaves this PC.</p>
          </div>
          <button onClick={add} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
            Add a folder
          </button>
        </div>
        <label className="flex cursor-pointer items-start gap-3">
          <input type="checkbox" className="mt-1 accent-accent" checked={props.watching} onChange={(e) => props.onWatching(e.target.checked)} />
          <span>
            <span className="font-semibold">Keep the indexes up to date</span>
            <span className="block text-soft">
              While Smriti is open it watches these folders, and scans one again a few seconds after pictures in it are added, changed, moved or deleted. Such a scan uses the models on this PC only; pictures go to
              an API only in a scan started here. Off: a folder is scanned when Scan again is pressed.
            </span>
          </span>
        </label>
        {folders.length === 0 && <p className="rounded-lg border border-dashed border-line p-8 text-center text-soft">Add a folder of pictures to begin.</p>}
        {folders.map((f) => (
          <FolderCard key={f.id} folder={f} hardware={hardware} {...props} />
        ))}
        <IndexesPlace
          refresh={`${folders.map((f) => f.id).join()} ${Object.values(props.versions).join()}`}
          scanning={folders.some((f) => active(props.progress[f.id]))}
          onMoved={onChanged}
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
  const [stageDone, stageTotal] = !p ? [0, 0] : p.stage === "vectors" ? [p.vectors_done, p.vectors_total] : p.stage === "objects" ? [p.objects_done, p.objects_total] : p.stage === "text" ? [p.text_done, p.text_total] : p.stage === "space" ? [p.space_done, p.space_total] : [p.done, p.found];
  const percent = stageTotal > 0 ? Math.min(100, (100 * stageDone) / stageTotal) : 0;
  const stageText = (q: Progress) =>
    q.stage === "vectors"
      ? `Preparing pictures for search by text: ${count(q.vectors_done)} of ${count(q.vectors_total)}. Search already covers the ones done.`
      : q.stage === "kinds"
        ? "Sorting pictures into photos, screenshots, documents and graphics…"
        : q.stage === "events"
        ? "Grouping pictures into events…"
        : q.stage === "space"
        ? `Building an embedding space from an API (Settings, Embedding spaces): ${count(q.space_done)} of ${count(q.space_total)} vectors.`
        : q.stage === "text"
        ? `Describing each picture and reading the text in it: ${count(q.text_done)} of ${count(q.text_total)}. Search already works; this adds to it.`
        : `Finding the objects in each picture, for search by image: ${count(q.objects_done)} of ${count(q.objects_total)}`;
  const usd = (v: number | null) => `$${(v ?? 0) < 0.01 ? (v ?? 0).toFixed(4) : (v ?? 0).toFixed(2)}`;
  const waiting = plan && plan.enabled && plan.pending > 0 && !busy && !folder.missing ? plan : null;
  const over = (plan?.estimate_usd ?? 0) > (plan?.limit_usd ?? 0);

  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <h2 className="truncate text-base font-semibold">
            {folder.display_name}
            {selected === folder.id && <span className="ml-2 rounded bg-accent/15 px-1.5 py-0.5 text-xs font-medium text-accent">shown in the gallery</span>}
          </h2>
          <p className="selectable truncate text-soft" title={folder.path}>
            {folder.path}
          </p>
        </div>
        <button className={button} onClick={() => onSelect(folder.id)}>
          Open
        </button>
      </div>

      {folder.missing ? (
        <p className="mt-3 text-warn">This folder is not there right now. Reconnect its drive, or use Relocate if it moved. Its index is kept.</p>
      ) : (
        stats && (
          <p className="mt-3 text-soft">
            <b className="font-semibold text-ink">{count(stats.assets)}</b> pictures in {count(stats.files)} files
            {stats.aliases > 0 && <> · {count(stats.aliases)} near-duplicates</>}
            {stats.to_embed > 0 && <> · {stats.embedded >= stats.to_embed ? "all searchable" : `${count(stats.embedded)} searchable`}{stats.with_objects < stats.to_embed ? `, objects in ${count(stats.with_objects)}` : ""}{stats.described > 0 ? `, ${stats.described >= stats.to_describe ? "all" : count(stats.described)} described` : ""}</>} · index {bytes(stats.index_bytes)} · last scanned {when(folder.last_indexed_at)}
          </p>
        )
      )}

      {stats?.skipped.map((s) => (
        <p key={s.kind} className="mt-1 text-soft">
          {count(s.count)} {skippedLabel[s.kind] ?? s.kind} {s.count === 1 ? "file was" : "files were"} not read.
          {s.kind === "heic" && hardware?.heic_hint ? ` ${hardware.heic_hint}` : s.kind !== "heic" ? " This format is not supported yet." : ""}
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
            {p.state === "running" && p.stage === "catalogue" && (p.scanning ? `Looking for pictures… ${count(p.found)} found, ${count(p.done)} done` : `${count(p.done)} of ${count(p.found)}`)}
            {p.state === "paused" && (p.scanning ? `Paused. ${count(p.found)} found so far, ${count(p.done)} done` : `Paused at ${count(p.done)} of ${count(p.found)}`)}
            {p.state === "cancelled" && `Stopped at ${count(p.done)} of ${count(p.found)}. The next scan continues from here.`}
            {p.state === "done" && `Scan finished: ${count(p.added)} new, ${count(p.linked)} moved or copied, ${count(p.unchanged)} unchanged${p.errors ? `, ${count(p.errors)} could not be read` : ""}.`}
            {p.state === "failed" && <span className="selectable text-bad">The scan stopped: {p.message}</span>}
          </p>
        </div>
      )}

      {waiting && waiting.local && (
        <p className={`mt-2 ${waiting.ready ? "text-soft" : "text-warn"}`}>
          {count(waiting.pending)} {waiting.pending === 1 ? "picture has" : "pictures have"} no description yet.{" "}
          {waiting.ready ? "Scan now writes them, on this PC." : "The describing models are not downloaded yet: see Settings, Models."}
        </p>
      )}
      {waiting && !waiting.local && (
        <div className="mt-3 rounded-md border border-line p-3">
          <p>
            {count(waiting.pending)} {waiting.pending === 1 ? "picture is" : "pictures are"} waiting to be described by <b className="font-semibold">{waiting.engine}</b>. A small copy of each picture is sent to that API, once. Estimated cost{" "}
            <b className="font-semibold">{usd(waiting.estimate_usd)}</b>
            {over ? `, which is over the spending limit of ${usd(waiting.limit_usd)} set in Settings` : ""}.
          </p>
          {waiting.retention && <p className="mt-1 text-soft">{waiting.retention}</p>}
          {!waiting.ready && <p className="mt-1 text-warn">No key is saved for this API: see Settings, API keys.</p>}
          <div className="mt-2 flex flex-wrap gap-2">
            <button className={`${button} ${waiting.ready ? "border-accent text-accent" : ""}`} disabled={!waiting.ready} onClick={() => act(commands.confirmSending(folder.id, true).then(() => onScan(folder.id, over)))}>
              {waiting.confirmed ? (over ? "Describe, over the limit" : "Describe now") : over ? "Send and describe, over the limit" : "Send and describe"}
            </button>
            {waiting.confirmed && (
              <button className={button} onClick={() => act(commands.confirmSending(folder.id, false).then(() => setTick((t) => t + 1)))}>
                Do not send this folder
              </button>
            )}
          </div>
        </div>
      )}

      <div className="mt-3 flex flex-wrap items-center gap-2">
        {busy ? (
          <>
            <button className={button} onClick={() => commands.pauseIndexing(folder.id, p?.state !== "paused")}>
              {p?.state === "paused" ? "Resume" : "Pause"}
            </button>
            <button className={button} onClick={() => commands.cancelIndexing(folder.id)}>
              Stop
            </button>
          </>
        ) : (
          <button className={button} disabled={folder.missing} onClick={() => onScan(folder.id)}>
            Scan now
          </button>
        )}
        <button className={button} disabled={busy} onClick={relocate}>
          Relocate…
        </button>
        {stats && stats.errors > 0 && (
          <button className={button} onClick={() => (errors ? setErrors(null) : commands.folderErrors(folder.id).then(setErrors))}>
            {errors ? "Hide" : "Show"} {count(stats.errors)} unreadable {stats.errors === 1 ? "file" : "files"}
          </button>
        )}
        {plan?.enabled && stats && stats.described > 0 && !busy && !again && (
          <button className={button} onClick={() => setAgain(true)}>
            Describe again…
          </button>
        )}
        {again && (
          <span className="flex items-center gap-2">
            Forget this folder's descriptions and write them again with {plan?.engine}?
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
              Describe again
            </button>
            <button className={button} onClick={() => setAgain(false)}>
              Keep
            </button>
          </span>
        )}
        <div className="flex-1" />
        {confirming ? (
          <span className="flex items-center gap-2">
            Delete this folder's index? The pictures are not touched.
            <button
              className={`${button} border-bad text-bad`}
              disabled={removing}
              onClick={() => {
                setRemoving(true);
                act(commands.removeFolder(folder.id)).finally(() => setRemoving(false));
              }}
            >
              {removing ? "Removing…" : "Remove"}
            </button>
            <button className={button} onClick={() => setConfirming(false)}>
              Keep
            </button>
          </span>
        ) : (
          <button className={button} disabled={busy} onClick={() => setConfirming(true)}>
            Remove…
          </button>
        )}
      </div>

      {errors && (
        <ul className="selectable mt-3 max-h-48 overflow-y-auto rounded border border-line p-2 text-soft">
          {errors.map((e) => (
            <li key={e.rel_path} className="py-0.5">
              <span className="text-ink">{e.rel_path}</span>: {e.message}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
