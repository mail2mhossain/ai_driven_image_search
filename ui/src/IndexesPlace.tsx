import { Channel } from "@tauri-apps/api/core";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import { commands, type IndexesFolder, type IndexesMove_Serialize as IndexesMove } from "./bindings";
import { bytes } from "./format";
import { rich, said, t } from "./i18n";

const button = "rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40";

/** Where the indexes are kept, and moving them to another folder. `refresh` changes when a
 * scan ends or a folder is added or removed, so the size is read again. */
export default function IndexesPlace({ refresh, scanning, onMoved }: { refresh: unknown; scanning: boolean; onMoved: () => void }) {
  const [place, setPlace] = useState<IndexesFolder | null>(null);
  // The folder asked for (null: the default one) and what moving there would mean.
  const [asked, setAsked] = useState<{ folder: string | null; plan: IndexesMove } | null>(null);
  const [moving, setMoving] = useState<[number, number] | null>(null);
  const [note, setNote] = useState<{ text: string; bad?: boolean } | null>(null);
  const read = () => commands.indexesFolder().then(setPlace, () => {});
  useEffect(() => {
    read();
  }, [refresh]);

  const ask = async (folder: string | null) => {
    setNote(null);
    try {
      setAsked({ folder, plan: await commands.planIndexesMove(folder) });
    } catch (e) {
      setNote({ text: said(String(e)), bad: true });
    }
  };
  const choose = async () => {
    const path = await open({ directory: true, multiple: false, title: t("Choose the folder to keep the indexes in") });
    if (path) ask(path);
  };
  const move = async () => {
    if (!asked) return;
    const { folder } = asked;
    setAsked(null);
    setMoving([0, asked.plan.needed_bytes ?? 0]);
    const channel = new Channel<[number | null, number | null]>();
    channel.onmessage = ([done, total]) => setMoving([done ?? 0, total ?? 0]);
    try {
      const target = await commands.moveIndexes(folder, channel);
      setNote({ text: t("The indexes are now in {folder}.", { folder: target }) });
    } catch (e) {
      setNote({ text: `${said(String(e))} ${t("The indexes are where they were.")}`, bad: true });
    } finally {
      setMoving(null);
      read();
      onMoved();
    }
  };

  const plan = asked?.plan;
  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <h2 className="font-semibold">{t("Where the indexes are kept")}</h2>
      <div className="selectable mt-1 break-all">
        {place?.path ?? ""}
        {place && <span className="text-soft"> · {bytes(place.bytes)}</span>}
      </div>
      <p className="mt-1 text-soft">
        {t("What Smriti learns about the pictures of every folder: about 5 to 6 GB for 50,000 pictures. Another folder can be chosen, for example on a larger drive; the indexes are moved there. The drive must be one of this PC, not a network drive.")}
      </p>
      {!moving && !asked && (
        <div className="mt-2 flex items-center gap-2">
          <button className={button} disabled={scanning} onClick={choose}>
            {t("Change…")}
          </button>
          {place?.chosen && (
            <button className={button} disabled={scanning} title={place.default_path} onClick={() => ask(null)}>
              {t("Use the default folder")}
            </button>
          )}
          {scanning && <span className="text-soft">{t("Not while a folder is being scanned.")}</span>}
        </div>
      )}
      {place?.chosen && !moving && !asked && <p className="selectable mt-2 break-all text-soft">{t("The default folder is {folder}.", { folder: place.default_path })}</p>}
      {plan && (
        <div className="mt-3 rounded-md border border-line p-3">
          <div className="selectable break-all">
            {rich("Move the indexes to {folder}?", { folder: <span className="font-semibold">{plan.target}</span> })}
          </div>
          {plan.problem ? (
            <p role="alert" className="selectable mt-1 text-bad">
              {said(plan.problem)}
            </p>
          ) : (
            <p className="mt-1 text-soft">
              {plan.same_drive ? t("{size} to move, on the same drive, so it takes a moment.", { size: bytes(plan.needed_bytes) }) : plan.free_bytes != null ? t("{size} to move; {free} free there.", { size: bytes(plan.needed_bytes), free: bytes(plan.free_bytes) }) : t("{size} to move.", { size: bytes(plan.needed_bytes) })}{" "}
              {t("Search and scans wait until the move is done. If it fails or is cancelled, the indexes stay where they are.")}
              {plan.drive === "removable" && <span className="mt-1 block text-bad">{t("This is a removable drive. While it is not connected, the folders cannot be searched or scanned.")}</span>}
            </p>
          )}
          <div className="mt-2 flex gap-2">
            {!plan.problem && (
              <button className="rounded-md bg-accent px-3 py-1.5 font-semibold text-accent-ink" onClick={move}>
                {t("Move")}
              </button>
            )}
            <button className={button} onClick={() => setAsked(null)}>
              {t(plan.problem ? "Close" : "Keep them here")}
            </button>
          </div>
        </div>
      )}
      {moving && (
        <div className="mt-3">
          <div className="h-2 overflow-hidden rounded bg-ink/10">
            <div className="h-full bg-accent" style={{ width: `${moving[1] > 0 ? Math.min(100, (moving[0] / moving[1]) * 100) : 0}%` }} />
          </div>
          <div className="mt-2 flex items-center gap-3">
            <span className="text-soft">
              {t("Moving the indexes: {done} of {total}", { done: bytes(moving[0]), total: bytes(moving[1]) })}
            </span>
            <button className={button} onClick={() => commands.cancelIndexesMove()}>
              {t("Cancel")}
            </button>
          </div>
        </div>
      )}
      {note && (
        <p role={note.bad ? "alert" : "status"} className={`selectable mt-2 break-all ${note.bad ? "text-bad" : "text-soft"}`}>
          {note.text}
        </p>
      )}
    </section>
  );
}
