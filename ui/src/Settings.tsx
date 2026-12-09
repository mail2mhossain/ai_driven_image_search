import { useEffect, useState } from "react";
import { commands, type GraphicsUse, type HardwareInfo_Serialize as Hardware, type Profile, type Settings_Serialize as Settings } from "./bindings";
import { bytes } from "./format";
import { ModelDownload, type ModelsState } from "./Models";

export default function SettingsScreen({ settings, models, onChange }: { settings: Settings; models: ModelsState; onChange: (s: Settings) => void }) {
  const [hardware, setHardware] = useState<Hardware | null>(null);
  useEffect(() => {
    commands.hardwareInfo().then(setHardware);
  }, []);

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
        </section>
        <section className="rounded-lg border border-line bg-panel p-4">
          <h2 className="text-base font-semibold">Models</h2>
          <p className="mb-3 text-soft">All of them run on this PC. A folder is indexed with one profile; after a change of profile, folders are indexed again at their next scan.</p>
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
      </div>
    </div>
  );
}
