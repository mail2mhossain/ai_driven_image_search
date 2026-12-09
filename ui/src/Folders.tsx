import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { commands, type FileError, type FolderStats, type Folder_Serialize as Folder, type HardwareInfo_Serialize as Hardware, type Progress_Serialize as Progress } from "./bindings";
import { active, bytes, count, skippedLabel, when } from "./format";

type Props = {
  folders: Folder[];
  selected: string | null;
  progress: Record<string, Progress>;
  versions: Record<string, number>;
  onChanged: () => void;
  onSelect: (id: string) => void;
  onScan: (id: string) => void;
  onProblem: (message: string) => void;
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
        {folders.length === 0 && <p className="rounded-lg border border-dashed border-line p-8 text-center text-soft">Add a folder of pictures to begin.</p>}
        {folders.map((f) => (
          <FolderCard key={f.id} folder={f} hardware={hardware} {...props} />
        ))}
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

  useEffect(() => {
    commands.folderStats(folder.id).then(setStats).catch(() => setStats(null));
    setErrors(null);
  }, [folder.id, version]);

  const act = (job: Promise<unknown>) => job.then(onChanged).catch((e) => onProblem(String(e)));
  const relocate = async () => {
    const path = await pickFolder();
    if (path) act(commands.relocateFolder(folder.id, path));
  };

  const button = "rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40";
  const [stageDone, stageTotal] = !p ? [0, 0] : p.stage === "vectors" ? [p.vectors_done, p.vectors_total] : p.stage === "objects" ? [p.objects_done, p.objects_total] : [p.done, p.found];
  const percent = stageTotal > 0 ? Math.min(100, (100 * stageDone) / stageTotal) : 0;
  const stageText = (q: Progress) =>
    q.stage === "vectors"
      ? `Preparing pictures for search by text: ${count(q.vectors_done)} of ${count(q.vectors_total)}. Search already covers the ones done.`
      : `Finding the objects in each picture, for search by image: ${count(q.objects_done)} of ${count(q.objects_total)}`;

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
            {stats.to_embed > 0 && <> · {stats.embedded >= stats.to_embed ? "all searchable" : `${count(stats.embedded)} searchable`}{stats.with_objects < stats.to_embed ? `, objects in ${count(stats.with_objects)}` : ""}</>} · index {bytes(stats.index_bytes)} · last scanned {when(folder.last_indexed_at)}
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
