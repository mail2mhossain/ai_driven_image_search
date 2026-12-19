import { commands, type Profile, type Settings_Serialize as Settings } from "./bindings";
import { bytes } from "./format";
import { pickFolder } from "./Folders";
import { said, t } from "./i18n";
import type { ModelsState } from "./Models";

type Props = {
  models: ModelsState;
  settings: Settings;
  onSettings: (s: Settings) => void;
  /** A folder was added here: it is scanned, and the Folders screen takes over. */
  onAdded: (id: string) => void;
  onLater: () => void;
  onProblem: (message: string) => void;
};

/** The first thing a new user sees: what has to be downloaded before Smriti can search, and the button that does it. */
export default function Welcome({ models: state, settings, onSettings, onAdded, onLater, onProblem }: Props) {
  const { models: m, download, start, stop } = state;
  if (!m) return null;
  const running = download?.state === "running";
  const ready = m.missing_bytes === 0;
  const begun = running || ready || (download != null && download.state !== "done");
  const percent = download && download.total_bytes ? Math.min(100, (100 * (download.done_bytes ?? 0)) / download.total_bytes) : 0;

  const add = async () => {
    const path = await pickFolder();
    if (!path) return;
    try {
      onAdded((await commands.addFolder(path)).id);
    } catch (e) {
      onProblem(String(e));
    }
  };

  const profile = (value: Profile, label: string, detail: string) => (
    <label className={`flex items-start gap-3 rounded-md border border-line p-3 has-checked:border-accent ${running ? "opacity-60" : "cursor-pointer"}`}>
      <input type="radio" name="first-profile" className="mt-1 accent-accent" disabled={running} checked={m.profile === value} onChange={() => onSettings({ ...settings, profile: value })} />
      <span>
        <span className="font-semibold">
          {label}
          {m.proposed === value && <span className="ml-2 font-normal text-soft">{t("suggested for this PC")}</span>}
        </span>
        <span className="block text-soft">{detail}</span>
      </span>
    </label>
  );

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-2xl flex-col gap-4 p-6">
        <div>
          <h1 className="text-xl font-semibold">{t("Welcome to Smriti")}</h1>
          <p className="mt-1 text-soft">
            {t("Smriti finds pictures by what they show. The models that do this run on this PC, so pictures and searches never leave it. They are downloaded once, and then need no internet.")}
          </p>
        </div>

        <section className="rounded-lg border border-line bg-panel p-4">
          <h2 className="text-base font-semibold">{t("First, the models")}</h2>
          {!ready && (
            <div className="mt-3 flex flex-col gap-2">
              {profile("standard", t("Standard"), t("The better one, most of all for Bengali. Needs a graphics card with 3 GB or more and 12 GB of memory."))}
              {profile("light", t("Light"), t("Smaller downloads and usable without a graphics card. Bengali queries are weaker."))}
            </div>
          )}
          {running && (
            <div className="mt-3">
              <div className="h-1.5 overflow-hidden rounded bg-ink/10" role="progressbar" aria-valuenow={Math.round(percent)} aria-valuemin={0} aria-valuemax={100}>
                <div className="h-full bg-accent" style={{ width: `${percent}%` }} />
              </div>
              <p className="mt-1 text-soft">
                {download.file ? said(download.file) : t("Starting")} · {t("{done} of {total}", { done: bytes(download.done_bytes), total: bytes(download.total_bytes) })}
              </p>
            </div>
          )}
          {download?.state === "failed" && <p className="selectable mt-2 text-bad">{t("The download stopped: {message} What has arrived is kept.", { message: said(download.message) })}</p>}
          {download?.state === "cancelled" && <p className="mt-2 text-soft">{t("Download stopped. It continues from where it was.")}</p>}
          {ready ? (
            <p className="mt-2">{t("The models are on this PC.")}</p>
          ) : (
            <div className="mt-3 flex flex-wrap items-center gap-2">
              {running ? (
                <button onClick={stop} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
                  {t("Stop")}
                </button>
              ) : (
                <button onClick={start} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
                  {download && download.state !== "done" ? t("Continue the download") : t("Download the models ({size})", { size: bytes(m.missing_bytes) })}
                </button>
              )}
              {!begun && (
                <button onClick={onLater} className="rounded-md border border-line px-4 py-2 hover:bg-ink/5">
                  {t("Later")}
                </button>
              )}
              {!begun && <span className="text-soft">{t("Later, the download is under Settings, Models.")}</span>}
            </div>
          )}
        </section>

        {begun && (
          <section className="rounded-lg border border-line bg-panel p-4">
            <h2 className="text-base font-semibold">{t(ready ? "Now, a folder of pictures" : "Meanwhile, a folder of pictures")}</h2>
            <p className="mt-1 text-soft">
              {ready
                ? t("Smriti reads the folder once and builds its index. Pictures stay where they are.")
                : t("Smriti lists the folder's pictures now, and prepares them for search by itself when the models have arrived. Pictures stay where they are.")}
            </p>
            <button onClick={add} className="mt-3 rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
              {t("Add a folder")}
            </button>
          </section>
        )}
      </div>
    </div>
  );
}
