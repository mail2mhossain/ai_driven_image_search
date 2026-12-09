import { useEffect, useState } from "react";
import { commands, type GraphicsUse, type HardwareInfo_Serialize as Hardware, type Profile, type Settings_Serialize as Settings } from "./bindings";
import { EnginesSection, KeysSection, SpendingSection } from "./Engines";
import { bytes } from "./format";
import { ModelDownload, type ModelsState } from "./Models";

export default function SettingsScreen({ settings, models, onChange }: { settings: Settings; models: ModelsState; onChange: (s: Settings) => void }) {
  const [hardware, setHardware] = useState<Hardware | null>(null);
  // Bumped when a key is saved, deleted or tested: the pickers and the ledger are read again.
  const [keysVersion, setKeysVersion] = useState(0);
  const [modelWork, setModelWork] = useState<{ busy?: string; note?: string; bad?: boolean }>({});
  const installedAny = models.models?.files.some((f) => f.installed) ?? false;
  const modelAction = (busy: string, work: () => Promise<string>) => {
    setModelWork({ busy });
    work()
      .then((note) => setModelWork({ note }))
      .catch((e) => setModelWork({ note: String(e), bad: true }))
      .finally(() => models.refresh());
  };
  const verify = () =>
    modelAction("Checking the files…", () =>
      commands.verifyModels().then((bad) => (bad.length ? `Damaged and deleted: ${bad.join(", ")}. Download again to replace ${bad.length === 1 ? "it" : "them"}.` : "Every installed file is intact.")),
    );
  const remove = () => {
    if (window.confirm("Delete the downloaded model files of this profile? Indexes are kept. Search stops working until the files are downloaded again."))
      modelAction("Deleting…", () => commands.deleteModels().then(() => "The model files were deleted."));
  };
  useEffect(() => {
    commands.hardwareInfo().then(setHardware);
    // The model files may have changed on disk since the app started.
    models.refresh();
  }, [models.refresh]);

  const option = (value: GraphicsUse, label: string, detail: string) => (
    <label className="flex cursor-pointer items-start gap-3 rounded-md border border-line p-3 has-checked:border-accent">
      <input type="radio" name="graphics" className="mt-1 accent-accent" checked={settings.graphics_use === value} onChange={() => onChange({ ...settings, graphics_use: value })} />
      <span>
        <span className="font-semibold">{label}</span>
        <span className="block text-soft">{detail}</span>
      </span>
    </label>
  );

  const m = models.models;
  const profile = (value: Profile, label: string, detail: string) => (
    <label className="flex cursor-pointer items-start gap-3 rounded-md border border-line p-3 has-checked:border-accent">
      <input type="radio" name="profile" className="mt-1 accent-accent" checked={m?.profile === value} onChange={() => onChange({ ...settings, profile: value })} />
      <span>
        <span className="font-semibold">
          {label}
          {m?.proposed === value && <span className="ml-2 font-normal text-soft">suggested for this PC</span>}
        </span>
        <span className="block text-soft">{detail}</span>
      </span>
    </label>
  );
  const modelState = (x: { state: string; device: string | null; self_test: boolean | null; note: string | null }) =>
    x.state === "ready"
      ? `ready on the ${x.device === "gpu" ? "graphics card" : "processor"}${x.self_test ? ", check passed" : ""}${x.note ? ` (${x.note})` : ""}`
      : x.state === "failed"
        ? `failed: ${x.note ?? ""}`
        : x.state === "loading"
          ? "loading…"
          : "installed, loads when first used";

  const card = hardware?.cards[0];
  const autoDetail = !hardware
    ? "Checking this PC…"
    : hardware.auto_uses_gpu
      ? `Uses the graphics card on this PC (${card?.name}).`
      : hardware.cards.length === 0
        ? "No graphics card was found, so the processor is used."
        : `The graphics card cannot be used here, so the processor is used.`;

  return (
    <div className="h-full overflow-y-auto">
      <div className="mx-auto flex max-w-3xl flex-col gap-4 p-6">
        <h1 className="text-xl font-semibold">Settings</h1>
        <EnginesSection settings={settings} onChange={onChange} keysVersion={keysVersion} />
        <KeysSection onChanged={() => setKeysVersion((v) => v + 1)} />
        <section className="rounded-lg border border-line bg-panel p-4">
          <h2 className="text-base font-semibold">Processor</h2>
          <p className="mb-3 text-soft">Where the models run. With Auto, a model that fails its check on the graphics card runs on the processor instead.</p>
          <h3 className="mb-2 font-semibold">Graphics use</h3>
          <div className="flex flex-col gap-2">
            {option("auto", "Auto", autoDetail)}
            {option("off", "Off", "Everything runs on the processor. Slower, and works on every PC.")}
          </div>
          {hardware && (
            <dl className="selectable mt-4 grid grid-cols-[auto_1fr] gap-x-6 gap-y-1 text-soft">
              <dt>Graphics card</dt>
              <dd className="text-ink">{hardware.cards.length ? hardware.cards.map((c) => `${c.name} (${(c.dedicated_mb / 1024).toFixed(1)} GB)`).join(", ") : "none found"}</dd>
              <dt>{hardware.gpu_provider_name}</dt>
              <dd className="text-ink">{hardware.gpu_provider == null ? "not checked" : hardware.gpu_provider ? "available" : "not available"}</dd>
              <dt>Processor threads</dt>
              <dd className="text-ink">{hardware.cpu_threads}</dd>
            </dl>
          )}
          {hardware?.note && <p className="selectable mt-3 text-warn">{hardware.note}</p>}
          <label className="mt-4 flex items-center gap-3">
            <span className="font-semibold">Processor threads per model</span>
            <select
              className="rounded-md border border-line bg-panel px-2 py-1"
              value={settings.cpu_threads}
              onChange={(e) => onChange({ ...settings, cpu_threads: Number(e.target.value) })}
            >
              <option value={0}>All ({hardware?.cpu_threads ?? "…"})</option>
              {Array.from({ length: hardware?.cpu_threads ?? 0 }, (_, i) => i + 1).map((n) => (
                <option key={n} value={n}>
                  {n}
                </option>
              ))}
            </select>
            <span className="text-soft">Fewer leaves the PC freer for other work while a folder is indexed. Applies to models loaded from now on.</span>
          </label>
        </section>
        <section className="rounded-lg border border-line bg-panel p-4">
          <h2 className="text-base font-semibold">Models on this PC</h2>
          <p className="mb-3 text-soft">Downloaded once, then used with no internet. A folder is indexed with one profile; after a change of profile, folders are indexed again at their next scan.</p>
          <div className="flex flex-col gap-2">
            {profile("standard", "Standard", "The better one, most of all for Bengali. Needs a graphics card with 3 GB or more.")}
            {profile("light", "Light", "Smaller downloads and usable without a graphics card. Bengali queries are weaker.")}
          </div>
          {m && (
            <table className="selectable mt-4 w-full text-left">
              <tbody>
                {m.files.map((f, i) => {
                  const model = m.models.find((x) => x.name === f.label);
                  return (
                    <tr key={i} className="border-t border-line">
                      <td className="py-1.5 pr-4">{f.label}</td>
                      <td className="py-1.5 pr-4 text-soft">{bytes(f.bytes)}</td>
                      <td className={`py-1.5 ${model?.state === "failed" ? "text-bad" : "text-soft"}`}>
                        {!f.installed ? "not downloaded" : model ? modelState(model) : "installed"}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
          <div className="mt-3">
            <ModelDownload state={models} compact />
          </div>
          <div className="mt-3 flex items-center gap-2">
            <button onClick={verify} disabled={!installedAny || !!modelWork.busy} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40">
              Verify files
            </button>
            <button onClick={remove} disabled={!installedAny || !!modelWork.busy} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40">
              Delete files
            </button>
            <span className={`selectable ${modelWork.bad ? "text-bad" : "text-soft"}`}>{modelWork.busy ?? modelWork.note}</span>
          </div>
          <label className="mt-4 flex items-center gap-3">
            <span className="font-semibold">Objects kept per picture</span>
            <input
              type="number"
              min={1}
              max={16}
              value={settings.max_objects}
              onChange={(e) => onChange({ ...settings, max_objects: Math.min(16, Math.max(1, Number(e.target.value) || 8)) })}
              className="w-20 rounded-md border border-line bg-panel px-2 py-1"
            />
            <span className="text-soft">More finds smaller things and makes the index larger. Applies to pictures indexed from now on.</span>
          </label>
        </section>
        <SpendingSection settings={settings} onChange={onChange} version={keysVersion} />
        <section className="rounded-lg border border-line bg-panel p-4">
          <h2 className="text-base font-semibold">Privacy</h2>
          <label className="mt-2 flex cursor-pointer items-start gap-3">
            <input type="checkbox" className="mt-1 accent-accent" checked={settings.store_gps} onChange={(e) => onChange({ ...settings, store_gps: e.target.checked })} />
            <span>
              <span className="font-semibold">Keep where a picture was taken</span>
              <span className="block text-soft">The coordinates from the picture file are kept in the index on this PC. Off: only the name of the place is kept. Applies to pictures indexed from now on.</span>
            </span>
          </label>
        </section>
      </div>
    </div>
  );
}
