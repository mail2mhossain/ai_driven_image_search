import { getVersion } from "@tauri-apps/api/app";
import logo from "./korpustech-logo.png";
import { open } from "@tauri-apps/plugin-dialog";
import { useEffect, useState } from "react";
import {
  commands,
  type GraphicsUse,
  type Folder_Serialize as Folder,
  type HardwareInfo_Serialize as Hardware,
  type Progress_Serialize as Progress,
  type Profile,
  type Settings_Serialize as Settings,
} from "./bindings";
import { EnginesSection, KeysSection, SpendingSection } from "./Engines";
import { bytes } from "./format";
import { digits, rich, said, t } from "./i18n";
import { SpacesSection } from "./Spaces";
import { ModelDownload, type ModelsState } from "./Models";

type Tab =
  | "engines"
  | "spaces"
  | "models"
  | "keys"
  | "spending"
  | "processor"
  | "privacy"
  | "about";
const TABS: [Tab, string][] = [
  ["engines", "Engines"],
  ["spaces", "Embedding spaces"],
  ["models", "Models"],
  ["keys", "API keys"],
  ["spending", "Spending"],
  ["processor", "Processor"],
  ["privacy", "Privacy"],
  ["about", "About"],
];

/** What each model file is for, shown on its card. All are Apache 2.0. */
const MODEL_NOTES: [string, string][] = [
  ["Describer", "MIT · Florence-2 writes a short description of each picture and reads printed English."],
  ["Caption encoder", "MIT · Turns each description, and the query, into numbers, so a query in Bengali finds a description in English."],
  ["Text finder", "Apache 2.0 · Finds the lines of text in a picture."],
  ["Text reader", "Apache 2.0 · Reads the lines of Bengali text."],
  [
    "RF-DETR",
    "Apache 2.0 · Finds the objects in a picture, so one of them can be searched for.",
  ],
  [
    "DINOv2",
    "Apache 2.0 · Tells whether two pictures show the same object or place. Used by search by image.",
  ],
  [
    "Picture encoder",
    "Apache 2.0 · Turns each picture into the numbers that words are matched against.",
  ],
  [
    "Query encoder (",
    "Apache 2.0 · Turns a typed query, English or Bengali, into the same kind of numbers.",
  ],
  [
    "word list",
    "Apache 2.0 · Splits a query into the pieces the query encoder reads.",
  ],
];

export default function SettingsScreen({
  settings,
  models,
  onChange,
  folders,
  progress,
  onBuildSpace,
}: {
  settings: Settings;
  models: ModelsState;
  onChange: (s: Settings) => Promise<unknown> | void;
  folders: Folder[];
  progress: Record<string, Progress>;
  onBuildSpace: (folderId: string, space: string, overLimit: boolean) => void;
}) {
  const [hardware, setHardware] = useState<Hardware | null>(null);
  const [tab, setTab] = useState<Tab>("engines");
  const [version, setVersion] = useState("");
  const [texts, setTexts] = useState<[string, string] | null>(null);
  const [shown, setShown] = useState<"terms" | "components" | null>(null);
  useEffect(() => {
    commands.licenceTexts().then(setTexts);
  }, []);
  // Where the model files are kept, and who decided it: "own", "chosen" or "environment".
  const [modelsFolder, setModelsFolder] = useState<[string, string, string] | null>(null);
  const [folderProblem, setFolderProblem] = useState<string | null>(null);
  useEffect(() => {
    commands.modelsFolder().then(setModelsFolder);
  }, [settings.models_folder]);
  const moveModels = async (folder: string | null) => {
    setFolderProblem(null);
    try {
      await onChange({ ...settings, models_folder: folder });
    } catch (e) {
      setFolderProblem(said(String(e)));
    }
  };
  const chooseModelsFolder = async () => {
    const path = await open({ directory: true, multiple: false, title: t("Choose the folder that holds the models"), defaultPath: modelsFolder?.[0] });
    if (path) moveModels(path);
  };
  // Bumped when a key is saved, deleted or tested: the pickers and the ledger are read again.
  const [keysVersion, setKeysVersion] = useState(0);
  const [modelWork, setModelWork] = useState<{
    busy?: string;
    note?: string;
    bad?: boolean;
  }>({});
  const installedAny = models.models?.files.some((f) => f.installed) ?? false;
  const modelAction = (busy: string, work: () => Promise<string>) => {
    setModelWork({ busy });
    work()
      .then((note) => setModelWork({ note }))
      .catch((e) => setModelWork({ note: said(String(e)), bad: true }))
      .finally(() => models.refresh());
  };
  const verify = () =>
    modelAction(t("Checking the files…"), () =>
      commands
        .verifyModels()
        .then((bad) =>
          bad.length
            ? t(bad.length === 1 ? "Damaged and deleted: {files}. Download again to replace it." : "Damaged and deleted: {files}. Download again to replace them.", { files: bad.join(", ") })
            : t("Every installed file is intact."),
        ),
    );
  const remove = () => {
    if (
      window.confirm(
        t("Delete the downloaded model files of this profile? Indexes are kept. Search stops working until the files are downloaded again."),
      )
    )
      modelAction(t("Deleting…"), () =>
        commands.deleteModels().then(() => t("The model files were deleted.")),
      );
  };
  useEffect(() => {
    commands.hardwareInfo().then(setHardware);
    getVersion()
      .then(setVersion)
      .catch(() => {});
    // The model files may have changed on disk since the app started.
    models.refresh();
  }, [models.refresh]);

  const option = (value: GraphicsUse, label: string, detail: string) => (
    <label className="flex cursor-pointer items-start gap-3 rounded-md border border-line p-3 has-checked:border-accent">
      <input
        type="radio"
        name="graphics"
        className="mt-1 accent-accent"
        checked={settings.graphics_use === value}
        onChange={() => onChange({ ...settings, graphics_use: value })}
      />
      <span>
        <span className="font-semibold">{label}</span>
        <span className="block text-soft">{detail}</span>
      </span>
    </label>
  );

  const m = models.models;
  const profile = (value: Profile, label: string, detail: string) => (
    <label className="flex cursor-pointer items-start gap-3 rounded-md border border-line p-3 has-checked:border-accent">
      <input
        type="radio"
        name="profile"
        className="mt-1 accent-accent"
        checked={m?.profile === value}
        onChange={() => onChange({ ...settings, profile: value })}
      />
      <span>
        <span className="font-semibold">
          {label}
          {m?.proposed === value && (
            <span className="ml-2 font-normal text-soft">
              {t("suggested for this PC")}
            </span>
          )}
        </span>
        <span className="block text-soft">{detail}</span>
      </span>
    </label>
  );
  const modelState = (x: {
    state: string;
    device: string | null;
    self_test: boolean | null;
    note: string | null;
  }) =>
    x.state === "ready"
      ? `${t(x.device === "gpu" ? "ready on the graphics card" : "ready on the processor")}${x.self_test ? t(", check passed") : ""}${x.note ? ` (${said(x.note)})` : ""}`
      : x.state === "failed"
        ? t("failed: {message}", { message: said(x.note) })
        : x.state === "loading"
          ? t("loading…")
          : t("downloaded");

  const card = hardware?.cards[0];
  const autoDetail = !hardware
    ? t("Checking this PC…")
    : hardware.auto_uses_gpu
      ? t("Uses the graphics card on this PC ({card}).", { card: card?.name })
      : hardware.cards.length === 0
        ? t("No graphics card was found, so the processor is used.")
        : t("The graphics card cannot be used here, so the processor is used.");

  return (
    <div className="flex h-full">
      <nav
        aria-label={t("Settings")}
        className="flex w-52 shrink-0 flex-col gap-1 overflow-y-auto border-r border-line p-4"
      >
        <h1 className="mb-2 px-3 text-xl font-semibold">{t("Settings")}</h1>
        {TABS.map(([name, label]) => (
          <button
            key={name}
            onClick={() => setTab(name)}
            aria-current={tab === name ? "page" : undefined}
            className={`rounded-md border-l-4 px-3 py-2 text-left ${tab === name ? "border-accent bg-accent/10 font-semibold" : "border-transparent text-soft hover:bg-ink/5"}`}
          >
            {t(label)}
          </button>
        ))}
      </nav>
      <div className="min-w-0 flex-1 overflow-y-auto">
        <div className="mx-auto flex max-w-3xl flex-col gap-4 p-6">
          {tab === "engines" && (
            <section className="rounded-lg border border-line bg-panel p-4">
              <label className="flex cursor-pointer items-start gap-3">
                <input type="checkbox" className="mt-1 accent-accent" checked={settings.describe} onChange={(e) => onChange({ ...settings, describe: e.target.checked })} />
                <span>
                  <span className="font-semibold">{t("Describe pictures and read the text in them")}</span>
                  <span className="block text-soft">
                    {t("After a folder is made searchable, each picture gets a short description and the words printed in it are read, so search can find them. This is the slowest part of indexing. Off: scans skip it; what is already written is kept.")}
                  </span>
                </span>
              </label>
            </section>
          )}
          {tab === "engines" && (
            <EnginesSection
              settings={settings}
              onChange={onChange}
              keysVersion={keysVersion}
            />
          )}
          {tab === "spaces" && <SpacesSection settings={settings} onChange={onChange} folders={folders} progress={progress} onBuild={onBuildSpace} />}
          {tab === "keys" && (
            <KeysSection onChanged={() => setKeysVersion((v) => v + 1)} />
          )}
          {tab === "spending" && (
            <SpendingSection
              settings={settings}
              onChange={onChange}
              version={keysVersion}
            />
          )}
          {tab === "models" && (
            <section className="rounded-lg border border-line bg-panel p-4">
              <h2 className="text-base font-semibold">{t("Models on this PC")}</h2>
              <p className="mb-3 text-soft">
                {t("Downloaded once, then used with no internet. A folder is indexed with one profile. After a change of profile, the next scan of a folder prepares its pictures for search by text again; the objects found, the descriptions and what search by image uses are kept.")}
              </p>
              <div className="flex flex-col gap-2">
                {profile(
                  "standard",
                  t("Standard"),
                  t("The better one, most of all for Bengali. Needs a graphics card with 3 GB or more and 12 GB of memory."),
                )}
                {profile(
                  "light",
                  t("Light"),
                  t("Smaller downloads and usable without a graphics card. Bengali queries are weaker."),
                )}
              </div>
              {m && (
                <div className="selectable mt-4 flex flex-col gap-2">
                  {m.files.map((f, i) => {
                    const model = m.models.find((x) => x.name === f.label);
                    const failed = model?.state === "failed";
                    return (
                      <div
                        key={i}
                        className="flex items-center gap-4 rounded-md border border-line p-3"
                      >
                        <div className="min-w-0 flex-1">
                          <div className="font-semibold">{said(f.label)}</div>
                          <div className="text-soft">
                            {bytes(f.bytes)} ·{" "}
                            {t(
                              MODEL_NOTES.find(([key]) =>
                                f.label.includes(key),
                              )?.[1] ?? "",
                            )}
                          </div>
                        </div>
                        <div
                          className={`max-w-64 text-right ${failed ? "text-bad" : f.installed ? "text-accent" : "text-soft"}`}
                        >
                          {!f.installed
                            ? t("not downloaded")
                            : model
                              ? modelState(model)
                              : t("downloaded")}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
              <div className="mt-4 rounded-md border border-line p-3">
                <div className="font-semibold">{t("Models folder")}</div>
                <div className="selectable mt-1 break-all">{modelsFolder?.[0] ?? ""}</div>
                <p className="mt-1 text-soft">
                  {modelsFolder?.[1] === "environment"
                    ? t("Set by the SMRITI_MODELS_DIR variable of Windows, so it cannot be changed here.")
                    : t("Where the model files are kept and downloaded to. Choose another folder to use models that are already on this PC, or to keep them on another drive. Files are not moved: what the chosen folder lacks is offered for download.")}
                </p>
                {modelsFolder?.[1] !== "environment" && (
                  <div className="mt-2 flex items-center gap-2">
                    <button onClick={chooseModelsFolder} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
                      {t("Change…")}
                    </button>
                    {modelsFolder?.[1] === "chosen" && (
                      <button onClick={() => moveModels(null)} title={modelsFolder[2]} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
                        {t("Use the default folder")}
                      </button>
                    )}
                  </div>
                )}
                {modelsFolder?.[1] === "chosen" && <p className="selectable mt-2 break-all text-soft">{t("The default folder is {folder}, where Smriti keeps its models when no folder is chosen.", { folder: modelsFolder[2] })}</p>}
                {folderProblem && (
                  <p role="alert" className="selectable mt-2 text-bad">
                    {folderProblem}
                  </p>
                )}
              </div>
              <div className="mt-3">
                <ModelDownload state={models} compact />
              </div>
              <div className="mt-3 flex items-center gap-2">
                <button
                  onClick={verify}
                  disabled={!installedAny || !!modelWork.busy}
                  className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40"
                >
                  {t("Verify files")}
                </button>
                <button
                  onClick={remove}
                  disabled={!installedAny || !!modelWork.busy}
                  className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40"
                >
                  {t("Delete files")}
                </button>
                <span
                  className={`selectable ${modelWork.bad ? "text-bad" : "text-soft"}`}
                >
                  {modelWork.busy ?? modelWork.note}
                </span>
              </div>
              <label className="mt-4 flex items-center gap-3">
                <span className="font-semibold">{t("Objects kept per picture")}</span>
                <input
                  type="number"
                  min={1}
                  max={16}
                  value={settings.max_objects}
                  onChange={(e) =>
                    onChange({
                      ...settings,
                      max_objects: Math.min(
                        16,
                        Math.max(1, Number(e.target.value) || 8),
                      ),
                    })
                  }
                  className="w-20 rounded-md border border-line bg-panel px-2 py-1"
                />
                <span className="text-soft">
                  {t("More finds smaller things and makes the index larger. Applies to pictures indexed from now on.")}
                </span>
              </label>
            </section>
          )}
          {tab === "processor" && (
            <section className="rounded-lg border border-line bg-panel p-4">
              <h2 className="text-base font-semibold">{t("Processor")}</h2>
              <p className="mb-3 text-soft">
                {t("Where the models run. With Auto, a model that fails its check on the graphics card runs on the processor instead.")}
              </p>
              <h3 className="mb-2 font-semibold">{t("Graphics use")}</h3>
              <div className="flex flex-col gap-2">
                {option("auto", t("Auto"), autoDetail)}
                {option(
                  "off",
                  t("Off"),
                  t("Everything runs on the processor. Slower, and works on every PC."),
                )}
              </div>
              {hardware && (
                <dl className="selectable mt-4 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 text-soft">
                  <dt>{t("Graphics card")}</dt>
                  <dd className="text-ink">
                    {hardware.cards.length
                      ? hardware.cards
                          .map(
                            (c) =>
                              `${c.name} (${digits((c.dedicated_mb / 1024).toFixed(1))} GB)`,
                          )
                          .join(", ")
                      : t("none found")}
                  </dd>
                  <dt>{hardware.gpu_provider_name}</dt>
                  <dd className="text-ink">
                    {hardware.gpu_provider == null
                      ? t("not checked")
                      : hardware.gpu_provider
                        ? t("available")
                        : t("not available")}
                  </dd>
                  <dt>{t("Processor threads")}</dt>
                  <dd className="text-ink">{digits(hardware.cpu_threads)}</dd>
                  <dt>{t("Memory")}</dt>
                  <dd className="text-ink">
                    {hardware.memory_mb
                      ? `${digits((hardware.memory_mb / 1024).toFixed(1))} GB`
                      : t("not known")}
                  </dd>
                </dl>
              )}
              {hardware?.note && (
                <p className="selectable mt-3 text-warn">{said(hardware.note)}</p>
              )}
              <label className="mt-4 flex items-center gap-3">
                <span className="font-semibold">
                  {t("Processor threads per model")}
                </span>
                <select
                  className="rounded-md border border-line bg-panel px-2 py-1"
                  value={settings.cpu_threads}
                  onChange={(e) =>
                    onChange({
                      ...settings,
                      cpu_threads: Number(e.target.value),
                    })
                  }
                >
                  <option value={0}>
                    {t("All ({n})", { n: hardware?.cpu_threads ?? "…" })}
                  </option>
                  {Array.from(
                    { length: hardware?.cpu_threads ?? 0 },
                    (_, i) => i + 1,
                  ).map((n) => (
                    <option key={n} value={n}>
                      {digits(n)}
                    </option>
                  ))}
                </select>
                <span className="text-soft">
                  {t("Fewer leaves the PC freer for other work while a folder is indexed. Applies to models loaded from now on.")}
                </span>
              </label>
            </section>
          )}
          {tab === "privacy" && (
            <section className="rounded-lg border border-line bg-panel p-4">
              <h2 className="text-base font-semibold">{t("Privacy")}</h2>
              <label className="mt-2 flex cursor-pointer items-start gap-3">
                <input
                  type="checkbox"
                  className="mt-1 accent-accent"
                  checked={settings.store_gps}
                  onChange={(e) =>
                    onChange({ ...settings, store_gps: e.target.checked })
                  }
                />
                <span>
                  <span className="font-semibold">
                    {t("Keep where a picture was taken")}
                  </span>
                  <span className="block text-soft">
                    {t("The coordinates from the picture file are kept in the index on this PC. Off: only the name of the place is kept. Applies to pictures indexed from now on.")}
                  </span>
                </span>
              </label>
            </section>
          )}
          {tab === "about" && (
            <section className="rounded-lg border border-line bg-panel p-4">
              <h2 className="text-base font-semibold">{t("About")}</h2>
              <button
                onClick={() => commands.openKorpustech()}
                title={t("Open korpustech.com in the browser")}
                className="mt-3 block rounded focus-visible:outline-2 focus-visible:outline-accent"
              >
                <img src={logo} alt="KorpusTech" width={200} height={40} draggable={false} />
              </button>
              <p className="mt-2 text-lg">
                স্মৃতি <span className="font-semibold">Smriti</span>{" "}
                <span className="text-soft">
                  {version && t("version {version}", { version: digits(version) })}
                </span>
              </p>
              <p className="mt-2 text-soft">
                {t("Searches the pictures in a folder by what they show, in English or Bengali, and by another picture. The models run on this PC; pictures and queries stay on it unless an API is chosen under Engines.")}
              </p>
              <p className="mt-3">
                {rich("Free software by {maker}. Free of charge; not open source. It is downloaded only from korpustech.com.", {
                  maker: (
                    <button onClick={() => commands.openKorpustech()} className="font-semibold text-accent hover:underline">
                      KorpusTech
                    </button>
                  ),
                })}
              </p>
              <div className="mt-4 flex flex-wrap gap-2">
                <button
                  onClick={() => setShown(shown === "terms" ? null : "terms")}
                  aria-expanded={shown === "terms"}
                  className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5"
                >
                  {t("Terms of use")}
                </button>
                <button
                  onClick={() =>
                    setShown(shown === "components" ? null : "components")
                  }
                  aria-expanded={shown === "components"}
                  className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5"
                >
                  {t("Components and licences")}
                </button>
                <button
                  onClick={() => commands.openLogFolder()}
                  className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5"
                  title={t("The log says what the app did and what went wrong. It holds no pictures and no API keys.")}
                >
                  {t("Open the log folder")}
                </button>
              </div>
              {shown && texts && (
                <pre className="selectable mt-3 max-h-[28rem] overflow-auto whitespace-pre-wrap rounded-md border border-line bg-ink/5 p-3 font-mono text-[13px] leading-relaxed">
                  {shown === "terms" ? texts[0] : texts[1]}
                </pre>
              )}
              <p className="mt-4 text-soft">
                {t("Place names come from GeoNames (geonames.org), under CC BY 4.0. The log folder holds a plain text file that says what the app did and what went wrong, with no pictures and no API keys in it; it helps when reporting a problem.")}
              </p>
            </section>
          )}
        </div>
      </div>
    </div>
  );
}
