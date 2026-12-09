import { useCallback, useEffect, useState } from "react";
import { commands, type ApiStatus, type Choice, type KeyTest, type Role, type RoleOptions_Serialize as RoleOptions, type Settings_Serialize as Settings, type UsageRow } from "./bindings";
import { count } from "./format";

const usd = (v: number | null) => {
  const n = v ?? 0;
  return n > 0 && n < 0.01 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`;
};
const n = (v: number | null) => count(v ?? 0);
const same = (a: Choice, b: Choice) => a.engine === b.engine && a.model === b.model;

/** Settings → Engines: which engine does each job. Every default runs on this PC. */
export function EnginesSection({ settings, onChange, keysVersion }: { settings: Settings; onChange: (s: Settings) => void; keysVersion: number }) {
  const [roles, setRoles] = useState<RoleOptions[] | null>(null);
  useEffect(() => {
    commands.engineOptions().then(setRoles);
  }, [keysVersion]);

  const pick = (role: Role, value: string) => {
    const option = roles?.find((r) => r.role === role)?.options[Number(value)];
    if (option) onChange({ ...settings, engines: { ...settings.engines, [role]: option.choice } });
  };
  const usesQueryApi = settings.engines.understand.engine !== "local";

  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <h2 className="text-base font-semibold">Engines</h2>
      <p className="mb-3 text-soft">
        Which engine does each job. Everything runs on this PC unless an API is chosen here; an API needs its key below and an internet connection, and is paid for by its owner's account.
      </p>
      <div className="flex flex-col">
        {roles?.map((r) => {
          const chosen = r.role ? r.options.find((o) => same(o.choice, settings.engines[r.role!])) : r.options[0];
          return (
            <div key={r.label} className="grid grid-cols-[14rem_1fr] items-start gap-x-4 border-t border-line py-2.5">
              <div>
                <div className="font-semibold">{r.label}</div>
                <div className="text-soft">{r.detail}</div>
              </div>
              <div>
                {r.role ? (
                  <select
                    aria-label={r.label}
                    className="w-full rounded-md border border-line bg-panel px-2 py-1.5"
                    value={r.options.findIndex((o) => same(o.choice, settings.engines[r.role!]))}
                    onChange={(e) => pick(r.role!, e.target.value)}
                  >
                    {r.options.map((o, i) => (
                      <option key={i} value={i}>
                        {o.label}
                        {!o.local && !o.ready ? " (no key saved)" : ""}
                      </option>
                    ))}
                  </select>
                ) : (
                  <div className="py-1.5">{chosen?.label}</div>
                )}
                {chosen?.note && <div className={`mt-1 ${chosen.ready ? "text-soft" : "text-warn"}`}>{chosen.note}</div>}
              </div>
            </div>
          );
        })}
      </div>
      <label className="mt-3 flex cursor-pointer items-start gap-3 border-t border-line pt-3">
        <input type="checkbox" className="mt-1 accent-accent" checked={settings.send_query_text} onChange={(e) => onChange({ ...settings, send_query_text: e.target.checked })} />
        <span>
          <span className="font-semibold">Allow query text to be sent to an API</span>
          <span className="block text-soft">
            Only what is typed in the search box, and only to the API chosen for reading the query. Off: queries are read on this PC whatever is chosen above.
            {usesQueryApi && !settings.send_query_text && <span className="text-warn"> An API is chosen for reading the query, and this switch is off, so it is not used.</span>}
          </span>
        </span>
      </label>
    </section>
  );
}

/** Settings → API keys: save, delete and test. A saved key is never shown again. */
export function KeysSection({ onChanged }: { onChanged: () => void }) {
  const [apis, setApis] = useState<ApiStatus[]>([]);
  const [typed, setTyped] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState<string | null>(null);
  const [tests, setTests] = useState<Record<string, { ok?: KeyTest; error?: string }>>({});
  const refresh = useCallback(() => commands.apiStatus().then(setApis), []);
  useEffect(() => {
    refresh();
  }, [refresh]);

  const run = (engine: string, work: () => Promise<unknown>) => {
    setBusy(engine);
    setTests((t) => ({ ...t, [engine]: {} }));
    work()
      .catch((e) => setTests((t) => ({ ...t, [engine]: { error: String(e) } })))
      .finally(() => {
        setBusy(null);
        refresh();
        onChanged();
      });
  };
  const save = (engine: string) => run(engine, () => commands.saveApiKey(engine, typed[engine] ?? "").then(() => setTyped((t) => ({ ...t, [engine]: "" }))));
  const remove = (engine: string) => run(engine, () => commands.deleteApiKey(engine));
  const test = (engine: string) => run(engine, () => commands.testApiKey(engine).then((ok) => setTests((t) => ({ ...t, [engine]: { ok } }))));

  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <h2 className="text-base font-semibold">API keys</h2>
      <p className="mb-3 text-soft">
        A key is kept in Windows Credential Manager, not in Smriti's files, and is never shown again after it is saved. Test sends one small drawing that ships with Smriti (a house, a tree
        and the words SMRITI 42) and shows the reply; none of the pictures on this PC is sent.
      </p>
      {apis.map((a) => {
        const t = tests[a.engine];
        return (
          <div key={a.engine} className="border-t border-line py-3">
            <div className="flex items-center gap-3">
              <span className="w-32 font-semibold">{a.name}</span>
              <span className={a.has_key ? "text-accent" : "text-soft"}>{a.has_key ? "Key saved" : "No key"}</span>
            </div>
            <form
              className="mt-2 flex gap-2"
              onSubmit={(e) => {
                e.preventDefault();
                if (typed[a.engine]?.trim()) save(a.engine);
              }}
            >
              <input
                type="password"
                autoComplete="off"
                spellCheck={false}
                aria-label={`${a.name} key`}
                placeholder={a.has_key ? "Paste a new key to replace the saved one" : "Paste the key"}
                value={typed[a.engine] ?? ""}
                onChange={(e) => setTyped((x) => ({ ...x, [a.engine]: e.target.value }))}
                className="min-w-0 flex-1 rounded-md border border-line bg-panel px-2 py-1.5"
              />
              <button type="submit" disabled={busy !== null || !typed[a.engine]?.trim()} className="rounded-md bg-accent px-3 py-1.5 font-semibold text-accent-ink disabled:opacity-40">
                Save
              </button>
              <button type="button" disabled={busy !== null || !a.has_key} onClick={() => test(a.engine)} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40">
                {busy === a.engine ? "Working…" : "Test"}
              </button>
              <button type="button" disabled={busy !== null || !a.has_key} onClick={() => remove(a.engine)} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5 disabled:opacity-40">
                Delete
              </button>
            </form>
            <p className="mt-2 text-soft">{a.retention}</p>
            {t?.error && <p className="selectable mt-2 text-bad">{t.error}</p>}
            {t?.ok && (
              <div className="selectable mt-2 rounded-md bg-ink/5 p-2">
                <div>{t.ok.caption}</div>
                <div className="text-soft">
                  Text it read: {t.ok.text || "none"} · {t.ok.model} · {(t.ok.seconds ?? 0).toFixed(1)} s · {n(t.ok.usage.input_tokens)} tokens in, {n(t.ok.usage.output_tokens)} out · about{" "}
                  {usd(t.ok.usage.cost_usd)}
                </div>
              </div>
            )}
          </div>
        );
      })}
    </section>
  );
}

/** Settings → Spending: the limit, and what each API was used for. */
export function SpendingSection({ settings, onChange, version }: { settings: Settings; onChange: (s: Settings) => void; version: number }) {
  const [rows, setRows] = useState<UsageRow[]>([]);
  const [limit, setLimit] = useState(String(settings.spending_limit_usd));
  useEffect(() => {
    commands.usageReport(30).then(setRows);
  }, [version]);
  useEffect(() => setLimit(String(settings.spending_limit_usd)), [settings.spending_limit_usd]);

  const total = rows.reduce((sum, r) => sum + (r.cost_usd ?? 0), 0);
  const commit = () => {
    const value = Number(limit);
    if (limit.trim() !== "" && Number.isFinite(value) && value >= 0 && value !== settings.spending_limit_usd) onChange({ ...settings, spending_limit_usd: value });
    else setLimit(String(settings.spending_limit_usd));
  };

  return (
    <section className="rounded-lg border border-line bg-panel p-4">
      <h2 className="text-base font-semibold">Spending</h2>
      <p className="mb-3 text-soft">Before a paid run, Smriti shows the number of pictures and an estimate from the API's list prices. It asks first when the estimate is over this limit.</p>
      <label className="flex items-center gap-3">
        <span className="font-semibold">Ask first above</span>
        <span>$</span>
        <input
          type="number"
          min={0}
          step={1}
          value={limit}
          onChange={(e) => setLimit(e.target.value)}
          onBlur={commit}
          onKeyDown={(e) => e.key === "Enter" && commit()}
          aria-label="Spending limit in US dollars"
          className="w-24 rounded-md border border-line bg-panel px-2 py-1"
        />
        <span className="text-soft">per run. 0 asks every time.</span>
      </label>
      <h3 className="mt-4 mb-1 font-semibold">Last 30 days</h3>
      {rows.length === 0 ? (
        <p className="text-soft">No API has been used.</p>
      ) : (
        <table className="selectable w-full text-left">
          <thead className="text-soft">
            <tr>
              <th className="py-1 pr-4 font-normal">Day</th>
              <th className="py-1 pr-4 font-normal">API and model</th>
              <th className="py-1 pr-4 text-right font-normal">Requests</th>
              <th className="py-1 pr-4 text-right font-normal">Tokens in / out</th>
              <th className="py-1 text-right font-normal">Estimate</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i} className="border-t border-line">
                <td className="py-1.5 pr-4">{r.day}</td>
                <td className="py-1.5 pr-4">
                  {r.engine} · {r.model}
                </td>
                <td className="py-1.5 pr-4 text-right">{count(r.requests)}</td>
                <td className="py-1.5 pr-4 text-right">
                  {n(r.input_tokens)} / {n(r.output_tokens)}
                </td>
                <td className="py-1.5 text-right">{usd(r.cost_usd)}</td>
              </tr>
            ))}
            <tr className="border-t border-line font-semibold">
              <td className="py-1.5" colSpan={4}>
                Total
              </td>
              <td className="py-1.5 text-right">{usd(total)}</td>
            </tr>
          </tbody>
        </table>
      )}
      <p className="mt-2 text-soft">Estimates from list prices; the provider's own bill is what counts.</p>
    </section>
  );
}
