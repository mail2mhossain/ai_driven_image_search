import { useEffect, useState } from "react";
import { commands, type GraphicsUse, type HardwareInfo_Serialize as Hardware, type Settings_Serialize as Settings } from "./bindings";

export default function SettingsScreen({ settings, onChange }: { settings: Settings; onChange: (s: Settings) => void }) {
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
          <p className="mb-3 text-soft">Where the models run. Cataloguing a folder uses the processor only; this setting takes effect when search is added.</p>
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
      </div>
    </div>
  );
}
