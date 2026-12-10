import { useEffect, useState } from "react";
import { commands, type Folder_Serialize as Folder, type Progress_Serialize as Progress, type Settings_Serialize as Settings, type SpaceStatus_Serialize as Space } from "./bindings";
import { active, count } from "./format";

const usd = (v: number | null) => {
  const n = v ?? 0;
  return n > 0 && n < 0.0001 ? "less than $0.0001" : n > 0 && n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`;
};
const LOCAL = "";

type Props = {
  settings: Settings;
  onChange: (s: Settings) => void;
  folders: Folder[];
  progress: Record<string, Progress>;
  onBuild: (folderId: string, space: string, overLimit: boolean) => void;
};

/** Settings → Embedding spaces: a second set of vectors made by an API, beside the ones
 *  the models on this PC make. Which one search uses, and building one per folder. */
export function SpacesSection({ settings, onChange, folders, progress, onBuild }: Props) {
  const available = folders.filter((f) => !f.missing);
  const [folderId, setFolderId] = useState<string | null>(settings.selected_folder ?? available[0]?.id ?? null);
  const folder = available.find((f) => f.id === folderId) ?? available[0] ?? null;
  const [spaces, setSpaces] = useState<Space[] | null>(null);
  const [asking, setAsking] = useState<Space | null>(null); // the space whose build is being confirmed
  const [removing, setRemoving] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const [tick, setTick] = useState(0);
  const p = folder ? progress[folder.id] : undefined;
  const busy = active(p);
  const building = busy && p?.stage === "space";

  // Read again when the folder changes, when a run in it starts or ends, and every few
  // seconds while a space is being built.
  useEffect(() => {
    if (!folder) return setSpaces(null);
    commands
      .spaces(folder.id)
      .then(setSpaces)
      .catch((e) => setProblem(String(e)));
  }, [folder?.id, busy, tick, p?.state]);
  useEffect(() => {
    if (!building) return;
    const timer = setInterval(() => setTick((t) => t + 1), 3000);
    return () => clearInterval(timer);
  }, [building]);

  const known = spaces?.filter((s) => s.kind != null && s.api) ?? [];
  const choose = (kind: "pictures" | "captions", id: string) => onChange({ ...settings, spaces: { ...settings.spaces, [kind]: id === LOCAL ? null : id } });
  const picker = (kind: "pictures" | "captions", label: string, detail: string, local: string) => {
    const chosen = settings.spaces[kind] ?? LOCAL;
    const options = known.filter((s) => s.kind === kind);
    return (
      <div className="grid grid-cols-[14rem_1fr] items-start gap-x-4 border-t border-line py-2.5">
        <div>
          <div className="font-semibold">{label}</div>
          <div className="text-soft">{detail}</div>
        </div>
        <select value={chosen} onChange={(e) => choose(kind, e.target.value)} className="w-full rounded-md border border-line bg-panel px-2 py-1.5">
          <option value={LOCAL}>On this PC: {local}</option>
          {options.map((s) => (
            <option key={s.id} value={s.id}>
              API: {s.label}
            </option>
          ))}
          {chosen !== LOCAL && !options.some((s) => s.id === chosen) && <option value={chosen}>{chosen} (not in this version)</option>}
        </select>
      </div>
    );
  };
  const anyChosen = settings.spaces.pictures != null || settings.spaces.captions != null;

  const start = async (space: Space, overLimit: boolean) => {
    if (!folder) return;
    setAsking(null);
    setProblem(null);
    try {
      await commands.confirmSending(folder.id, true);
      onBuild(folder.id, space.id, overLimit);
    } catch (e) {
      setProblem(String(e));
    }
  };
  const remove = (space: Space) => {
    if (!folder) return;
    setRemoving(null);
    commands
      .deleteSpace(folder.id, space.id)
      .then(() => setTick((t) => t + 1))
      .catch((e) => setProblem(String(e)));
  };
  const button = "rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40";

  return (
    <>
      <section className="rounded-lg border border-line bg-panel p-4">
        <h2 className="text-base font-semibold">Embedding spaces</h2>
        <p className="mb-3 text-soft">
          Search compares a query with numbers made from each picture and from its description. The models on this PC make them, and that is all search needs. An API can make a second set, kept beside the first; whether it finds pictures better has not been measured.
        </p>
        {picker("pictures", "Query against the pictures", "What the picture shows.", "SigLIP 2")}
        {picker("captions", "Query against the descriptions", "What its description says.", "BGE-M3")}
        <p className="mt-2 text-soft">
          A space from an API answers only when it is complete in every folder searched and the API answers within a few seconds. Otherwise the model on this PC answers, and the search says so. Search by image always uses the models on this PC.
        </p>
        {anyChosen && (
          <label className="mt-3 flex cursor-pointer items-start gap-3">
            <input type="checkbox" className="mt-1 accent-accent" checked={settings.send_query_text} onChange={(e) => onChange({ ...settings, send_query_text: e.target.checked })} />
            <span>
              <span className="font-semibold">Send what is typed in the search box to the API</span>
              <span className="block text-soft">A space from an API can only be asked by sending it the query. {!settings.send_query_text && <span className="text-warn">This is off, so the models on this PC answer every search.</span>}</span>
            </span>
          </label>
        )}
      </section>

      <section className="rounded-lg border border-line bg-panel p-4">
        <div className="flex items-center gap-3">
          <h2 className="flex-1 text-base font-semibold">Spaces in a folder</h2>
          {available.length > 1 && (
            <select value={folder?.id ?? ""} onChange={(e) => setFolderId(e.target.value)} className="rounded-md border border-line bg-panel px-2 py-1.5">
              {available.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.display_name}
                </option>
              ))}
            </select>
          )}
        </div>
        {!folder && <p className="mt-2 text-soft">Add a folder of pictures on the Folders screen first.</p>}
        {folder && (
          <p className="mb-2 text-soft">
            Each folder has its own. The spaces of the models on this PC are part of the folder's index and are not listed here; they cannot be deleted.
          </p>
        )}
        {problem && (
          <p role="alert" className="selectable mb-2 rounded-md bg-bad/10 px-3 py-2 text-bad">
            {problem}
          </p>
        )}
        {building && p && (
          <div className="mb-2 flex items-center gap-3 rounded-md bg-accent/10 px-3 py-2">
            <span className="flex-1">
              Building a space in {folder?.display_name}: {count(p.space_done)} of {count(p.space_total)} vectors.
            </span>
            <button className={button} onClick={() => folder && commands.cancelIndexing(folder.id)}>
              Stop
            </button>
          </div>
        )}
        {folder && busy && !building && <p className="mb-2 text-soft">This folder is being scanned. A space can be built or deleted when the scan has finished.</p>}
        {folder && !busy && p?.stage === "space" && p.message && <p className={`selectable mb-2 ${p.state === "failed" ? "text-bad" : "text-soft"}`}>{p.message}</p>}
        {folder &&
          spaces?.map((s) => {
            const complete = s.exists && s.total > 0 && s.done >= s.total && !s.stale;
            const what = s.kind === "pictures" ? "pictures" : "descriptions";
            return (
              <div key={s.id} className="border-t border-line py-3">
                <div className="flex items-start gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="font-semibold">{s.label}</div>
                    <div className="text-soft">
                      {s.api ? `${s.api} · ` : ""}
                      {s.model} · {count(s.dim)} numbers a vector
                    </div>
                    <div className={s.stale ? "text-warn" : complete ? "text-good" : "text-soft"}>
                      {s.stale ??
                        (!s.exists
                          ? s.total === 0
                            ? `Not built. This folder has no ${what} to send yet.`
                            : `Not built. ${count(s.total)} ${what} would be sent, about ${usd(s.estimate_usd)} at list price.`
                          : complete
                            ? `Complete: ${count(s.done)} of ${count(s.total)} ${what}.`
                            : `${count(s.done)} of ${count(s.total)} ${what}. Not searched until it is complete; the rest costs about ${usd(s.estimate_usd)}.`)}
                    </div>
                    {s.api && !s.key_saved && <div className="text-soft">No key is saved for {s.api} (Settings, API keys).</div>}
                  </div>
                  {s.api && !s.stale && !complete && s.total > 0 && (
                    <button className={button} disabled={busy || !s.key_saved} onClick={() => setAsking(s)}>
                      {s.exists ? "Build the rest" : "Build…"}
                    </button>
                  )}
                  {s.exists && (
                    <button className={button} disabled={busy} onClick={() => setRemoving(s.id)}>
                      Delete
                    </button>
                  )}
                </div>
                {asking?.id === s.id && (
                  <div className="mt-2 rounded-md border border-line p-3">
                    <p className="font-semibold">Before this space is built</p>
                    <ul className="ml-5 list-disc text-soft">
                      <li>
                        {s.kind === "pictures"
                          ? `A small copy (512 pixels, without file name, date or place) of each of ${count(s.total - s.done)} pictures in ${folder.display_name} is sent to ${s.api}, once.`
                          : `The description of each of ${count(s.total - s.done)} pictures in ${folder.display_name} is sent to ${s.api}, once.`}{" "}
                        What {s.api} keeps is in Settings, API keys.
                      </li>
                      <li>It costs about {usd(s.estimate_usd)} at list price, paid by the owner of the key.</li>
                      <li>It cannot be searched without the internet: every search sends the query to {s.api} first.</li>
                      <li>It is tied to the model {s.model}. If {s.api} retires or changes that model, the space has to be deleted and built again.</li>
                      <li>Pictures added to the folder later are not in it until "Build the rest" is used.</li>
                    </ul>
                    {(s.estimate_usd ?? 0) > (settings.spending_limit_usd ?? 0) && <p className="mt-1 text-warn">This is more than the spending limit of {usd(settings.spending_limit_usd)} set in Settings.</p>}
                    <div className="mt-2 flex gap-2">
                      <button className="rounded-md bg-accent px-3 py-1.5 font-semibold text-accent-ink" onClick={() => start(s, (s.estimate_usd ?? 0) > (settings.spending_limit_usd ?? 0))}>
                        Send and build
                      </button>
                      <button className={button} onClick={() => setAsking(null)}>
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
                {removing === s.id && (
                  <div className="mt-2 rounded-md border border-line p-3">
                    <p>
                      Delete this space from {folder.display_name}? Its {count(s.done)} vectors are removed from this PC. The folder's pictures and its own index are not touched. Building it again sends everything again.
                    </p>
                    <div className="mt-2 flex gap-2">
                      <button className="rounded-md bg-bad px-3 py-1.5 font-semibold text-white" onClick={() => remove(s)}>
                        Delete the space
                      </button>
                      <button className={button} onClick={() => setRemoving(null)}>
                        Cancel
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
      </section>
    </>
  );
}
