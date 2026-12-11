import { convertFileSrc } from "@tauri-apps/api/core";
import { getCurrentWebview } from "@tauri-apps/api/webview";
import { open } from "@tauri-apps/plugin-dialog";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  commands,
  type Facets,
  type Filters_Deserialize as Filters,
  type Folder_Serialize as Folder,
  type ImageQuery_Deserialize as ImageQuery,
  type QueryPicture,
  type SearchHit_Serialize as Hit,
  type SearchResponse_Serialize as Response,
} from "./bindings";
import { count, day } from "./format";
import { digits, said, t } from "./i18n";
import { ModelDownload, type ModelsState } from "./Models";

type Mode = "text" | "image";
type Source = { path: string } | { folder_id: string; asset_id: number };
type Props = { folders: Folder[]; models: ModelsState; visible: boolean; versions: Record<string, number>; openEvent: string | null; onEventOpened: () => void };
/** The top results in the order a vision model gave them, for the response they belong to. */
type Reorder = { of: Response; order: number[]; model: string; seconds: number; note: string | null };
/** Results a vision model may be asked to look at. */
const RERANKED = 20;

/** How many of the best pictures a search shows: the choices, and the one used until the
 *  user picks another. The choice is kept between runs of the app. */
const LIMITS = [20, 50, 100, 200, 500];
const savedLimit = () => {
  const n = Number(localStorage.getItem("results-shown"));
  return LIMITS.includes(n) ? n : 20;
};
const TILE = 208;
const EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "webp", "heic", "heif"];

export default function Search({ folders, models, visible, versions, openEvent, onEventOpened }: Props) {
  const [limit, setLimit] = useState(savedLimit);
  const chooseLimit = (n: number) => {
    localStorage.setItem("results-shown", String(n));
    setLimit(n);
  };
  const [mode, setMode] = useState<Mode>("text");
  const [scope, setScope] = useState<string[] | null>(null); // null: every folder
  const [text, setText] = useState("");
  const [asked, setAsked] = useState(""); // the text of the results on screen
  const [source, setSource] = useState<Source | null>(null);
  const [picture, setPicture] = useState<QueryPicture | null>(null);
  const [region, setRegion] = useState<number[] | null>(null);
  const [sceneWeight, setSceneWeight] = useState(0.5);
  const [results, setResults] = useState<Record<Mode, Response | null>>({ text: null, image: null });
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const [openKey, setOpenKey] = useState<string | null>(null);
  const [filters, setFilters] = useState<Filters>({}); // chosen in the filter bar
  const [keep, setKeep] = useState<string[]>([]); // kinds of filter not to read out of the query
  const [facets, setFacets] = useState<Facets | null>(null);
  const latest = useRef(0);

  const available = folders.filter((f) => !f.missing);
  const ids = (scope ?? available.map((f) => f.id)).filter((id) => available.some((f) => f.id === id));
  const idsKey = ids.join(",");
  // Results are read again when a scan adds pictures to a searched folder.
  const indexKey = ids.map((id) => versions[id] ?? 0).join(",");
  // A scan changes the index every few seconds. A search that takes longer than that (the
  // first one loads its model) must not be thrown away and started again each time, or it
  // never ends while the scan runs: the change is taken up when the search in flight is done.
  const [versionKey, setVersionKey] = useState(indexKey);

  const run = useCallback(async (which: Mode, job: () => Promise<Response>) => {
    const ticket = ++latest.current;
    setBusy(true);
    setProblem(null);
    try {
      const r = await job();
      if (ticket === latest.current) setResults((old) => ({ ...old, [which]: r }));
    } catch (e) {
      if (ticket === latest.current) setProblem(said(String(e)));
    } finally {
      if (ticket === latest.current) setBusy(false);
    }
  }, []);

  useEffect(() => {
    if (!busy) setVersionKey(indexKey);
  }, [busy, indexKey]);

  const filtersKey = JSON.stringify(filters);
  const filtered = Object.values(filters).some((v) => v != null);
  const keepKey = keep.join(",");
  // A new question starts with every filter the rules can read out of it.
  const searchText = (query: string) => {
    setAsked(query);
    setKeep([]);
  };
  // The question, the filters, the scope or the index changed: ask again.
  useEffect(() => {
    if ((asked.trim() || filtered) && idsKey) run("text", () => commands.searchText(asked, idsKey.split(","), limit, filters, keep));
    else setResults((old) => ({ ...old, text: null }));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [asked, filtersKey, keepKey, idsKey, versionKey, limit]);

  useEffect(() => {
    if (idsKey) commands.facets(idsKey.split(",")).then(setFacets).catch(() => setFacets(null));
    else setFacets(null);
  }, [idsKey, versionKey]);

  // A chip was removed: a filter from the bar is cleared; one read out of the query is not
  // read again, and its words go back to being searched for.
  const removeFilter = (field: string, fromQuery: boolean) => {
    if (fromQuery) setKeep((k) => [...k, field]);
    else if (field === "date") setFilters((f) => ({ ...f, after: null, before: null }));
    else if (field === "kind") setFilters((f) => ({ ...f, kind: null, not_kind: null }));
    else setFilters((f) => ({ ...f, [field]: null }));
  };

  // Show one event: its pictures in the order they were taken, with nothing else asked.
  const showEvent = (key: string) => {
    const folder = key.slice(0, key.lastIndexOf(":"));
    setMode("text");
    setText("");
    setAsked("");
    setKeep([]);
    setOpenKey(null);
    setScope((s) => (s && !s.includes(folder) ? [...s, folder] : s));
    setFilters({ event: key });
  };
  useEffect(() => {
    if (!openEvent) return;
    showEvent(openEvent);
    onEventOpened();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [openEvent]);

  // With a vision model chosen for it in Settings, the first results are looked at and
  // put in a better order. They are on screen first and move when the answer comes.
  const [reorder, setReorder] = useState<Reorder | null>(null);
  const textResponse = results.text;
  useEffect(() => {
    setReorder(null);
    const r = textResponse;
    if (!r || r.hits.length < 2 || !r.visual_query.trim()) return;
    let current = true;
    const top = r.hits.slice(0, RERANKED);
    commands
      .rerank(
        r.english ?? r.visual_query,
        top.map((h) => h.folder_id),
        top.map((h) => h.asset_id),
      )
      .then((x) => {
        if (current && x) setReorder({ of: r, order: x.order, model: x.model, seconds: x.seconds ?? 0, note: x.note });
      })
      .catch(() => {});
    return () => {
      current = false;
    };
  }, [textResponse]);

  const choose = useCallback((next: Source) => {
    setMode("image");
    setSource(next);
    setRegion(null);
    setPicture(null);
    setProblem(null);
    const query: ImageQuery = { ...next, scene_weight: 0.5 };
    commands.openQueryPicture(query).then(setPicture).catch((e) => setProblem(said(String(e))));
  }, []);

  // The picture, its region, the slider, the scope or the index changed: search again.
  useEffect(() => {
    if (!source || !picture || !idsKey) return;
    const query: ImageQuery = { ...source, region, scene_weight: sceneWeight };
    const timer = setTimeout(() => run("image", () => commands.searchImage(query, idsKey.split(","), limit, filters)), 120);
    return () => clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [source, picture, region, sceneWeight, idsKey, versionKey, filtersKey, run, limit]);

  // A picture file dropped on the window becomes the query.
  useEffect(() => {
    if (!visible) return;
    const off = getCurrentWebview().onDragDropEvent((e) => {
      if (e.payload.type !== "drop") return;
      const path = e.payload.paths.find((p) => EXTENSIONS.includes(p.slice(p.lastIndexOf(".") + 1).toLowerCase()));
      if (path) choose({ path });
      else setProblem(t("That file is not a JPEG, PNG, BMP, WebP or HEIC picture."));
    });
    return () => {
      off.then((f) => f());
    };
  }, [visible, choose]);

  const pick = async () => {
    const path = await open({ multiple: false, title: t("Choose a picture to search with"), filters: [{ name: t("Pictures"), extensions: EXTENSIONS }] });
    if (path) choose({ path });
  };

  const ready = mode === "text" ? models.models?.text_ready : models.models?.image_ready || models.models?.text_ready;
  const response = results[mode];
  const reordered = mode === "text" && response && reorder?.of === response ? reorder : null;
  const hits = !response ? [] : reordered ? [...reordered.order.map((i) => response.hits[i]).filter(Boolean), ...response.hits.slice(reordered.order.length)] : response.hits;
  const opened = response?.hits.find((h) => `${h.folder_id}:${h.asset_id}` === openKey) ?? null;
  const modeButton = (m: Mode, label: string) => (
    <button onClick={() => setMode(m)} aria-pressed={mode === m} className={`rounded-md px-3 py-1.5 ${mode === m ? "bg-accent font-semibold text-accent-ink" : "text-soft hover:bg-ink/5"}`}>
      {label}
    </button>
  );

  return (
    <div className={`h-full flex-col ${visible ? "flex" : "hidden"}`}>
      <div className="flex flex-wrap items-center gap-3 border-b border-line px-4 py-2">
        <div className="flex gap-1 rounded-lg border border-line p-0.5">
          {modeButton("text", t("By text"))}
          {modeButton("image", t("By image"))}
        </div>
        {mode === "text" ? (
          <form
            className="flex min-w-72 flex-1 gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              searchText(text);
            }}
          >
            <input
              value={text}
              onChange={(e) => setText(e.target.value)}
              placeholder={t("Describe the picture, in English or বাংলা")}
              autoFocus
              className="selectable min-w-0 flex-1 rounded-md border border-line bg-panel px-3 py-1.5 text-base outline-accent focus:outline-2"
            />
            <button disabled={!ready || !ids.length} className="rounded-md bg-accent px-4 py-1.5 font-semibold text-accent-ink disabled:opacity-40">
              {t("Search")}
            </button>
          </form>
        ) : (
          <div className="flex flex-1 items-center gap-3">
            <button onClick={pick} disabled={!ready} className="rounded-md bg-accent px-4 py-1.5 font-semibold text-accent-ink disabled:opacity-40">
              {t("Choose a picture…")}
            </button>
            <span className="text-soft">{t('or drop one on the window, or use "Find similar" on any result')}</span>
          </div>
        )}
        <Scope folders={available} ids={ids} onChange={setScope} />
      </div>

      {facets && <FilterBar facets={facets} filters={filters} onChange={setFilters} />}

      {problem && (
        <p role="alert" className="selectable border-b border-line bg-bad/10 px-4 py-2 text-bad">
          {problem}
        </p>
      )}

      <div className="flex min-h-0 flex-1">
        {mode === "image" && picture && (
          <QueryPanel picture={picture} region={region} onRegion={setRegion} sceneWeight={sceneWeight} onSceneWeight={setSceneWeight} objectsReady={models.models?.image_ready ?? false} />
        )}
        <div className="min-h-0 flex-1 overflow-y-auto">
          {!ready && <div className="px-4">{models.models ? <ModelDownload state={models} /> : null}</div>}
          {ready && available.length === 0 && <p className="p-8 text-center text-soft">{t("Add a folder of pictures on the Folders screen to search it.")}</p>}
          {ready && response && <Notes response={response} folders={folders} mode={mode} busy={busy} onRemove={removeFilter} reordered={reordered} onEvent={showEvent} limit={limit} onLimit={chooseLimit} />}
          {ready && !response && !busy && available.length > 0 && (
            <p className="p-8 text-center text-soft">
              {t(mode === "text" ? "Type what the picture shows: a place, a thing, a moment. Bengali and English both work." : "Choose a picture to find the same object, the same place or the same kind of scene.")}
            </p>
          )}
          {ready && !response && busy && <p className="p-8 text-center text-soft">{t("Searching… the first search after starting the app waits for the model to load.")}</p>}
          {ready && response && (
            <div className="grid gap-3 p-4" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${TILE}px, 1fr))` }}>
              {hits.map((h) => (
                <Result key={`${h.folder_id}:${h.asset_id}`} hit={h} mode={mode} open={opened === h} onOpen={() => setOpenKey(opened === h ? null : `${h.folder_id}:${h.asset_id}`)} folder={folders.length > 1 ? folders.find((f) => f.id === h.folder_id)?.display_name : undefined} onSimilar={() => choose({ folder_id: h.folder_id, asset_id: h.asset_id })} />
              ))}
            </div>
          )}
          {ready && response && response.hits.length === 0 && !response.coverage.every((c) => c.excluded) && <p className="p-8 text-center text-soft">{t("Nothing was found.")}</p>}
        </div>
        {opened && <Detail hit={opened} onEvent={opened.event_id != null && filters.event !== `${opened.folder_id}:${opened.event_id}` ? () => showEvent(`${opened.folder_id}:${opened.event_id}`) : undefined} phrase={mode === "text" ? (response?.english ?? response?.visual_query ?? "") : ""} folder={folders.find((f) => f.id === opened.folder_id)?.display_name} onClose={() => setOpenKey(null)} />}
      </div>
    </div>
  );
}

/** Which folders are searched. */
function Scope({ folders, ids, onChange }: { folders: Folder[]; ids: string[]; onChange: (ids: string[] | null) => void }) {
  if (folders.length < 2) return null;
  const all = ids.length === folders.length;
  return (
    <details className="relative">
      <summary className="cursor-pointer list-none rounded-md border border-line px-3 py-1.5 text-soft hover:bg-ink/5">
        {all ? t("In all folders") : ids.length === 1 ? t("In {folder}", { folder: folders.find((f) => f.id === ids[0])?.display_name }) : t("In {n} folders", { n: ids.length })} ▾
      </summary>
      <div className="absolute right-0 z-10 mt-1 flex min-w-56 flex-col gap-1 rounded-md border border-line bg-panel p-2 shadow-lg">
        {folders.map((f) => (
          <label key={f.id} className="flex cursor-pointer items-center gap-2 rounded px-2 py-1 hover:bg-ink/5">
            <input
              type="checkbox"
              className="accent-accent"
              checked={ids.includes(f.id)}
              onChange={(e) => {
                const next = e.target.checked ? [...ids, f.id] : ids.filter((id) => id !== f.id);
                onChange(next.length === folders.length ? null : next);
              }}
            />
            <span className="truncate">{f.display_name}</span>
          </label>
        ))}
      </div>
    </details>
  );
}

/** What the search covered: folders still being indexed, and folders left out with the reason. */
function Notes({ response, folders, mode, busy, onRemove, reordered, onEvent, limit, onLimit }: { limit: number; onLimit: (n: number) => void; response: Response; folders: Folder[]; mode: Mode; busy: boolean; onRemove: (field: string, fromQuery: boolean) => void; reordered: Reorder | null; onEvent: (key: string) => void }) {
  const name = (id: string) => folders.find((f) => f.id === id)?.display_name ?? id;
  const notes: { text: string; warn: boolean }[] = [];
  for (const c of response.coverage) {
    if (c.excluded) notes.push({ text: `${name(c.folder_id)}: ${said(c.excluded)}`, warn: true });
    else if (c.embedded < c.total) notes.push({ text: t("{folder}: {n} of {total} pictures are searchable so far. Scan the folder to index the rest.", { folder: name(c.folder_id), n: count(c.embedded), total: count(c.total) }), warn: false });
    else if (mode === "text" && c.described > 0 && c.described < c.total) notes.push({ text: t("{folder}: {n} of {total} pictures are described so far; the others are found by what they show, not by words printed in them.", { folder: name(c.folder_id), n: count(c.described), total: count(c.total) }), warn: false });
    else if (mode === "image" && c.with_objects < c.total) notes.push({ text: t("{folder}: objects are recorded for {n} of {total} pictures; the others are matched as whole scenes only.", { folder: name(c.folder_id), n: count(c.with_objects), total: count(c.total) }), warn: false });
  }
  return (
    <div className="px-4 pt-3 text-soft">
      <p className="flex flex-wrap items-center gap-x-3">
        <span>
          {t(response.hits.length === 1 ? "{n} picture" : "{n} pictures", { n: count(response.hits.length) })}
          {response.hits.length >= limit ? t(" (the best {n})", { n: limit }) : ""} · {t("{n} ms", { n: Math.round(response.took_ms ?? 0) })}
          {busy ? ` · ${t("searching…")}` : ""}
        </span>
        <span className="flex-1" />
        <label className="flex items-center gap-2">
          {t("Show at most")}
          <select value={limit} onChange={(e) => onLimit(Number(e.target.value))} className="rounded-md border border-line bg-panel px-2 py-1 text-ink">
            {LIMITS.map((n) => (
              <option key={n} value={n}>
                {t("{n} pictures", { n })}
              </option>
            ))}
          </select>
        </label>
      </p>
      {response.filters.length > 0 && (
        <p className="mt-1 flex flex-wrap items-center gap-1.5">
          {mode === "text" && response.visual_query && <span>{t("Looking for “{words}”", { words: response.visual_query })}</span>}
          {response.filters.map((f) => (
            <button
              key={f.field}
              onClick={() => onRemove(f.field, f.from_query)}
              title={t(f.from_query ? "Read out of the query. Click to search for these words instead." : "Chosen in the filter bar. Click to remove.")}
              className="rounded-full border border-accent bg-accent/15 px-2.5 py-0.5 text-accent hover:bg-accent/25"
            >
              {said(f.label)} ✕
            </button>
          ))}
        </p>
      )}
      {response.note && <p className="text-warn">{said(response.note)}</p>}
      {mode === "text" && response.answered_by.length > 0 && <p>{t("Answered with an embedding space from an API: {spaces}.", { spaces: response.answered_by.join("; ") })}</p>}
      {mode === "text" && response.english && <p className="selectable">{t("Also searched in English as “{words}”.", { words: response.english })}</p>}
      {mode === "text" && response.parts.length > 1 && <p className="selectable">{t("Each part was also searched on its own: {parts}.", { parts: response.parts.join(" · ") })}</p>}
      {reordered && <p className={reordered.note ? "text-warn" : ""}>{reordered.note ? said(reordered.note) : t("The first {n} were put in order by {model} after looking at them ({seconds} s).", { n: reordered.order.length, model: reordered.model, seconds: digits(reordered.seconds.toFixed(1)) })}</p>}
      {mode === "text" && response.events.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-2">
          {response.events.map((e) => (
            <button key={`${e.folder_id}:${e.event_id}`} onClick={() => onEvent(`${e.folder_id}:${e.event_id}`)} title={t("Show the pictures of this event")} className="flex max-w-md items-center gap-3 rounded-lg border border-line bg-panel p-1.5 pr-3 text-left hover:border-accent">
              {e.cover && <img src={convertFileSrc(e.cover)} alt="" draggable={false} className="h-12 w-12 shrink-0 rounded object-cover" />}
              <span className="min-w-0">
                <span className="block truncate font-semibold text-ink">{t("Event: {title}", { title: said(e.title) })}</span>
                <span className="block truncate text-sm">{said(e.summary)}</span>
              </span>
            </button>
          ))}
        </div>
      )}
      {notes.map((n) => (
        <p key={n.text} className={n.warn ? "text-warn" : ""}>
          {n.text}
        </p>
      ))}
    </div>
  );
}

const KINDS: [string, string][] = [
  ["photo", "photos"],
  ["screenshot", "screenshots"],
  ["document", "documents"],
  ["graphic", "graphics"],
];

/** The filters the searched folders offer. A list with nothing in it is not shown. */
function FilterBar({ facets, filters, onChange }: { facets: Facets; filters: Filters; onChange: (f: Filters) => void }) {
  if (!facets.years.length && !facets.places.length && !facets.cameras.length && !facets.kinds.length) return null;
  const select = "max-w-48 rounded-md border border-line bg-panel px-2 py-1 text-ink";
  const year = filters.after && filters.before && filters.after.slice(0, 4) === filters.before.slice(0, 4) ? filters.after.slice(0, 4) : "";
  const kind = filters.kind ? `only:${filters.kind}` : filters.not_kind ? `not:${filters.not_kind}` : "";
  const kinds = KINDS.filter(([k]) => facets.kinds.some((f) => f.value === k));
  return (
    <div className="flex flex-wrap items-center gap-2 border-b border-line px-4 py-1.5 text-soft">
      <span>{t("Only")}</span>
      {facets.years.length > 0 && (
        <select aria-label={t("Year")} className={select} value={year} onChange={(e) => onChange({ ...filters, after: e.target.value ? `${e.target.value}-01-01` : null, before: e.target.value ? `${e.target.value}-12-31` : null })}>
          <option value="">{t("any year")}</option>
          {facets.years.map((y) => (
            <option key={y.value} value={y.value}>
              {digits(y.label)} ({count(y.count)})
            </option>
          ))}
        </select>
      )}
      {facets.places.length > 0 && (
        <select aria-label={t("Place")} className={select} value={filters.place ?? ""} onChange={(e) => onChange({ ...filters, place: e.target.value || null })}>
          <option value="">{t("any place")}</option>
          {facets.places.map((p) => (
            <option key={p.value} value={p.value}>
              {p.label} ({count(p.count)})
            </option>
          ))}
        </select>
      )}
      {facets.cameras.length > 0 && (
        <select aria-label={t("Camera")} className={select} value={filters.camera ?? ""} onChange={(e) => onChange({ ...filters, camera: e.target.value || null })}>
          <option value="">{t("any camera")}</option>
          {facets.cameras.map((c) => (
            <option key={c.value} value={c.value}>
              {c.label} ({count(c.count)})
            </option>
          ))}
        </select>
      )}
      {kinds.length > 0 && (
        <select
          aria-label={t("Kind of picture")}
          className={select}
          value={kind}
          onChange={(e) => {
            const [how, k] = e.target.value.split(":");
            onChange({ ...filters, kind: how === "only" ? k : null, not_kind: how === "not" ? k : null });
          }}
        >
          <option value="">{t("any kind of picture")}</option>
          {kinds.map(([k, plural]) => (
            <option key={k} value={`only:${k}`}>
              {t("{kind} only", { kind: t(plural) })} ({count(facets.kinds.find((f) => f.value === k)?.count ?? 0)})
            </option>
          ))}
          {kinds
            .filter(([k]) => k !== "photo")
            .map(([k, plural]) => (
              <option key={`not-${k}`} value={`not:${k}`}>
                {t("hide {kind}", { kind: t(plural) })}
              </option>
            ))}
        </select>
      )}
    </div>
  );
}

const listName: Record<string, string> = { parts: "its parts, each on its own", event: "its event matches the query", filters: "passes the filters", words: "what the picture shows", caption: "its description", keywords: "words in its description or text", object: "same object or place", scene: "same kind of scene" };

/** A passage from the keyword index: the matched words arrive between two control characters. */
function Snippet({ text }: { text: string }) {
  return (
    <>
      {text.split("\u0002").map((part, i) => {
        if (i === 0) return part;
        const [hit, rest] = part.split("\u0003");
        return (
          <span key={i}>
            <mark className="rounded-sm bg-accent/25 px-0.5 text-ink">{hit}</mark>
            {rest}
          </span>
        );
      })}
    </>
  );
}

const modelName = (m: string) => (m.startsWith("local/") ? t("Florence-2 and the text reader, on this PC") : m.replace("/", ": "));

/** One result in full: its description, the text read in it, and why it was found. */
function Detail({ hit, phrase, folder, onClose, onEvent }: { hit: Hit; phrase: string; folder: string | undefined; onClose: () => void; onEvent?: () => void }) {
  const name = hit.rel_path.slice(hit.rel_path.lastIndexOf("/") + 1);
  // A result that came without a box is pointed at when it is opened: that takes a second
  // or two per picture, too long to do for every result.
  const [pointed, setPointed] = useState<{ boxes: number[][]; state: "idle" | "busy" | "done" | "failed"; message?: string }>({ boxes: [], state: "idle" });
  const stored = hit.bbox?.length === 4 ? [hit.bbox as number[]] : [];
  useEffect(() => {
    if (stored.length || !phrase.trim()) {
      setPointed({ boxes: [], state: "idle" });
      return;
    }
    let current = true;
    setPointed({ boxes: [], state: "busy" });
    commands
      .pointAt(hit.folder_id, hit.asset_id, phrase)
      .then((boxes) => current && setPointed({ boxes: boxes as number[][], state: "done" }))
      .catch((e) => current && setPointed({ boxes: [], state: "failed", message: String(e) }));
    return () => {
      current = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hit.folder_id, hit.asset_id, phrase]);
  const boxes = stored.length ? stored : pointed.boxes;
  return (
    <aside className="flex w-80 shrink-0 flex-col gap-3 overflow-y-auto border-l border-line p-4">
      <div className="flex items-start gap-2">
        <h2 className="selectable min-w-0 flex-1 break-words font-semibold">{name}</h2>
        <button onClick={onClose} aria-label={t("Close")} className="rounded px-2 text-soft hover:bg-ink/5">
          ✕
        </button>
      </div>
      <div className="relative self-center">
        <img src={convertFileSrc(hit.thumb)} alt={name} draggable={false} className="block max-h-64 rounded" />
        {boxes.map((b, i) => (
          <div key={i} className="pointer-events-none absolute rounded-sm border-2 border-accent shadow-[0_0_0_1px_rgba(0,0,0,0.5)]" style={{ left: `${100 * b[0]}%`, top: `${100 * b[1]}%`, width: `${100 * (b[2] - b[0])}%`, height: `${100 * (b[3] - b[1])}%` }} />
        ))}
      </div>
      {pointed.state === "busy" && <p className="text-soft">{t("Looking for where “{words}” is in the picture…", { words: phrase })}</p>}
      {pointed.state === "done" && pointed.boxes.length === 0 && <p className="text-soft">{t("No one part of the picture stands out for “{words}”.", { words: phrase })}</p>}
      {pointed.state === "failed" && <p className="text-soft">{said(pointed.message)}</p>}
      <p className="selectable break-words text-soft">
        {[folder, hit.rel_path, `${hit.width} × ${hit.height}`, day(hit.taken_at), hit.place].filter(Boolean).join(" · ")}
      </p>
      {hit.caption ? (
        <div>
          <h3 className="font-semibold">{t("Description")}</h3>
          <p className="selectable">{hit.caption}</p>
        </div>
      ) : (
        <p className="text-soft">{t("This picture is not described yet.")}</p>
      )}
      {hit.text && (
        <div>
          <h3 className="font-semibold">{t("Text in the picture")}</h3>
          <p className="selectable whitespace-pre-wrap break-words">{hit.text}</p>
        </div>
      )}
      {hit.text_model && <p className="text-soft">{t("Written by {model}.", { model: modelName(hit.text_model) })}</p>}
      <div>
        <h3 className="font-semibold">{t("Why it was found")}</h3>
        <ul className="text-soft">
          {hit.why.map((r) => (
            <li key={r.list} className="mt-1">
              {t("{list}: place {rank}", { list: t(listName[r.list] ?? r.list), rank: r.rank })}
              {r.object ? ` (${said(r.object)})` : ""}
              {r.snippet && (
                <span className="selectable block break-words text-ink">
                  <Snippet text={r.snippet} />
                </span>
              )}
            </li>
          ))}
        </ul>
      </div>
      {onEvent && (
        <button onClick={onEvent} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
          {t("More from this event")}
        </button>
      )}
      <button onClick={() => commands.revealInExplorer(hit.folder_id, hit.rel_path)} className="rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
        {t("Show the file")}
      </button>
    </aside>
  );
}

function Result({ hit, mode, folder, open, onOpen, onSimilar }: { hit: Hit; mode: Mode; folder: string | undefined; open: boolean; onOpen: () => void; onSimilar: () => void }) {
  const name = hit.rel_path.slice(hit.rel_path.lastIndexOf("/") + 1);
  // The whole picture is shown, not a square cut, so the object's box lands where it belongs.
  const scale = 1 / Math.max(hit.width, hit.height, 1);
  const w = `${100 * hit.width * scale}%`;
  const h = `${100 * hit.height * scale}%`;
  const box = hit.bbox?.length === 4 ? (hit.bbox as number[]) : null;
  const why = hit.why.map((r) => `${t("{list}: place {rank}", { list: t(listName[r.list] ?? r.list), rank: r.rank })}${r.object ? ` (${said(r.object)})` : ""}`);
  const reason =
    mode === "text"
      ? box && hit.object
        ? t("matches most at the {object}", { object: said(hit.object) })
        : ""
      : hit.why.map((r) => t(r.list === "object" ? "same object #{rank}" : "same scene #{rank}", { rank: r.rank })).join(" · ");
  const snippet = mode === "text" ? hit.why.find((r) => r.snippet)?.snippet : undefined;
  const caption = [folder, day(hit.taken_at), hit.place].filter(Boolean).join(" · ");
  return (
    <figure className="group m-0 min-w-0">
      <div
        onClick={onOpen}
        onDoubleClick={() => commands.revealInExplorer(hit.folder_id, hit.rel_path)}
        title={`${hit.rel_path}\n${hit.width} × ${hit.height}${hit.caption ? `\n${hit.caption}` : ""}\n${why.join("\n")}${hit.also.length ? `\n${t("Also at: {paths}", { paths: hit.also.join(", ") })}` : ""}\n${t("Click for details, double-click to show the file")}`}
        className={`relative flex aspect-square cursor-pointer items-center justify-center overflow-hidden rounded bg-ink/5 ${open ? "outline outline-2 outline-accent" : ""}`}
      >
        <div className="relative" style={{ width: w, height: h }}>
          <img src={convertFileSrc(hit.thumb)} alt={name} loading="lazy" decoding="async" draggable={false} className="h-full w-full" />
          {box && (
            <div
              className="pointer-events-none absolute rounded-sm border-2 border-accent shadow-[0_0_0_1px_rgba(0,0,0,0.5)]"
              style={{ left: `${100 * box[0]}%`, top: `${100 * box[1]}%`, width: `${100 * (box[2] - box[0])}%`, height: `${100 * (box[3] - box[1])}%` }}
            />
          )}
        </div>
        <button
          onClick={(e) => {
            e.stopPropagation();
            onSimilar();
          }}
          className="absolute bottom-1 right-1 rounded bg-black/70 px-2 py-1 text-xs text-white opacity-0 focus-visible:opacity-100 group-hover:opacity-100">
          {t("Find similar")}
        </button>
      </div>
      <figcaption className="mt-1 text-xs text-soft">
        <span className="block truncate">{name}</span>
        {caption && <span className="block truncate">{caption}</span>}
        {reason && <span className="block truncate text-accent">{reason}</span>}
        {snippet && (
          <span className="block truncate" title={snippet.replace(/[\u0002\u0003]/g, "")}>
            <Snippet text={snippet} />
          </span>
        )}
      </figcaption>
    </figure>
  );
}

/** The query picture, the objects found in it, and the slider between the two signals. */
function QueryPanel(props: { picture: QueryPicture; region: number[] | null; onRegion: (r: number[] | null) => void; sceneWeight: number; onSceneWeight: (w: number) => void; objectsReady: boolean }) {
  const { picture, region, onRegion, sceneWeight, onSceneWeight, objectsReady } = props;
  const same = (a: number[] | null, b: (number | null)[]) => a != null && a.every((v, i) => v === b[i]);
  // A rectangle drawn on the picture with the mouse becomes the query.
  const [draft, setDraft] = useState<number[] | null>(null);
  const start = useRef<[number, number] | null>(null);
  const at = (e: React.PointerEvent<HTMLDivElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), Math.min(1, Math.max(0, (e.clientY - r.top) / r.height))];
  };
  const drawn = region != null && !picture.objects.some((o) => same(region, o.bbox));
  const shown = draft ?? (drawn ? region : null);
  return (
    <aside className="flex w-80 shrink-0 flex-col gap-3 overflow-y-auto border-r border-line p-4">
      <div
        className="relative cursor-crosshair touch-none self-center"
        onPointerDown={(e) => {
          if (e.target instanceof HTMLButtonElement) return;
          start.current = at(e);
          e.currentTarget.setPointerCapture(e.pointerId);
        }}
        onPointerMove={(e) => {
          if (!start.current) return;
          const [x, y] = at(e);
          const [sx, sy] = start.current;
          setDraft([Math.min(sx, x), Math.min(sy, y), Math.max(sx, x), Math.max(sy, y)]);
        }}
        onPointerUp={() => {
          // A click without a drag draws nothing.
          if (draft && draft[2] - draft[0] > 0.03 && draft[3] - draft[1] > 0.03) onRegion(draft);
          start.current = null;
          setDraft(null);
        }}
      >
        <img src={convertFileSrc(picture.preview)} alt={picture.name} draggable={false} className="block max-h-80 max-w-full rounded" />
        {shown && (
          <div className="pointer-events-none absolute rounded-sm border-2 border-dashed border-accent bg-accent/20" style={{ left: `${100 * shown[0]}%`, top: `${100 * shown[1]}%`, width: `${100 * (shown[2] - shown[0])}%`, height: `${100 * (shown[3] - shown[1])}%` }} />
        )}
        {picture.objects.map((o, i) => {
          const b = o.bbox as number[];
          const on = same(region, o.bbox);
          return (
            <button
              key={i}
              onClick={() => onRegion(on ? null : b)}
              title={t("Search for this {object} only", { object: said(o.class_name) })}
              aria-pressed={on}
              className={`absolute rounded-sm border-2 ${on ? "border-accent bg-accent/20" : "border-white/80 hover:border-accent"} shadow-[0_0_0_1px_rgba(0,0,0,0.5)]`}
              style={{ left: `${100 * b[0]}%`, top: `${100 * b[1]}%`, width: `${100 * (b[2] - b[0])}%`, height: `${100 * (b[3] - b[1])}%` }}
            />
          );
        })}
      </div>
      <p className="selectable truncate text-soft" title={picture.name}>
        {picture.name} · {picture.width} × {picture.height}
      </p>
      {picture.objects.length > 0 && (
        <div className="flex flex-wrap gap-1.5">
          <button onClick={() => onRegion(null)} aria-pressed={region == null} className={`rounded-full border px-2.5 py-0.5 ${region == null ? "border-accent bg-accent/15 text-accent" : "border-line text-soft hover:bg-ink/5"}`}>
            {t("Whole picture")}
          </button>
          {picture.objects.map((o, i) => {
            const on = same(region, o.bbox);
            return (
              <button key={i} onClick={() => onRegion(on ? null : (o.bbox as number[]))} aria-pressed={on} className={`rounded-full border px-2.5 py-0.5 ${on ? "border-accent bg-accent/15 text-accent" : "border-line text-soft hover:bg-ink/5"}`}>
                {said(o.class_name)}
              </button>
            );
          })}
        </div>
      )}
      {!objectsReady && <p className="text-warn">{t("The object models are not downloaded yet, so pictures are matched as whole scenes only.")}</p>}
      <label className="flex flex-col gap-1">
        <span className="flex justify-between text-soft">
          <span>{t("Same object or place")}</span>
          <span>{t("Same kind of scene")}</span>
        </span>
        <input type="range" min={0} max={1} step={0.05} value={sceneWeight} onChange={(e) => onSceneWeight(Number(e.target.value))} className="accent-accent" aria-label={t("Balance between the same object and the same kind of scene")} />
      </label>
      <p className="text-soft">{t("Click a box or a name to search for that object alone, or drag a rectangle on the picture to search for that part of it.")}</p>
    </aside>
  );
}
