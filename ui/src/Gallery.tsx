import { useVirtualizer } from "@tanstack/react-virtual";
import { convertFileSrc } from "@tauri-apps/api/core";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { commands, type EventInfo_Serialize as EventInfo, type Folder_Serialize as Folder, type GalleryItem_Serialize as Item, type Progress_Serialize as Progress, type SimilarPage_Serialize as SimilarPage } from "./bindings";
import { active, count, day, when } from "./format";
import { rich, said, t } from "./i18n";

const PAGE = 200;
const SETS = 50; // sets of similar shots read at a time
const CELL = 176; // smallest width of a tile, in CSS pixels
const GAP = 8;
const CAPTION = 22;

type Props = { folder: Folder; version: number; progress: Progress | undefined; onScan: () => void; onOpenEvent: (key: string) => void };

/** The selected folder's pictures, newest first. Only the rows on screen exist in the page,
 *  and only the pages those rows need are read, so 50,000 pictures scroll like 50. */
export default function Gallery({ folder, version, progress, onScan, onOpenEvent }: Props) {
  const [view, setView] = useState<"pictures" | "events" | "similar">("pictures");
  // The first page of similar shots; "Show more" reads further ones.
  const [similar, setSimilar] = useState<SimilarPage | null>(null);
  useEffect(() => {
    commands
      .similarSets(folder.id, 0, SETS)
      .then(setSimilar)
      .catch(() => setSimilar({ total: 0, pictures: 0, sets: [] }));
  }, [folder.id, version]);
  const moreSimilar = () =>
    similar &&
    commands
      .similarSets(folder.id, similar.sets.length, SETS)
      .then((next) => setSimilar({ ...next, sets: [...similar.sets, ...next.sets] }))
      .catch(() => {});
  const [events, setEvents] = useState<EventInfo[] | null>(null);
  useEffect(() => {
    commands
      .events([folder.id])
      .then(setEvents)
      .catch(() => setEvents([]));
  }, [folder.id, version]);
  const scroller = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  const [total, setTotal] = useState<number | null>(null);
  const [pages, setPages] = useState<Map<number, Item[]>>(new Map());
  const fetched = useRef(new Map<number, number>()); // page -> version it was read at
  const [failed, setFailed] = useState<string | null>(null);

  useLayoutEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setWidth(el.clientWidth));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const inner = Math.max(0, width - 2 * GAP);
  const columns = Math.max(1, Math.floor((inner + GAP) / (CELL + GAP)));
  const tile = Math.floor((inner - (columns - 1) * GAP) / columns);
  const rows = Math.ceil((total ?? 0) / columns);

  const virtual = useVirtualizer({ count: rows, getScrollElement: () => scroller.current, estimateSize: () => tile + CAPTION + GAP, overscan: 3 });
  useEffect(() => virtual.measure(), [tile, virtual]);

  const items = virtual.getVirtualItems();
  const first = items.length ? Math.floor((items[0].index * columns) / PAGE) : 0;
  const last = items.length ? Math.floor((items[items.length - 1].index * columns + columns - 1) / PAGE) : 0;

  // Read the pages on screen that were never read, or were read before the index last changed.
  useEffect(() => {
    for (let page = first; page <= last; page++) {
      if (fetched.current.get(page) === version) continue;
      fetched.current.set(page, version);
      commands
        .galleryPage(folder.id, page * PAGE, PAGE)
        .then((result) => {
          setTotal(result.total);
          setPages((old) => new Map(old).set(page, result.items));
        })
        .catch((e) => {
          fetched.current.delete(page);
          setFailed(String(e));
        });
    }
  }, [folder.id, version, first, last]);

  const busy = active(progress);
  if (failed) return <p className="selectable p-6 text-bad">{t("The gallery could not be read: {message}", { message: said(failed) })}</p>;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 px-4 py-2 text-soft">
        <span>
          {rich("{n} pictures in {folder}", { n: <b className="font-semibold text-ink">{total == null ? "…" : count(total)}</b>, folder: folder.display_name })}
        </span>
        {busy && progress && (
          <span>
            · {t("scanning, {done} of {found}", { done: count(progress.done), found: count(progress.found) })}
            {progress.scanning ? "+" : ""}
          </span>
        )}
        <div className="flex-1" />
        <div className="flex gap-1 rounded-lg border border-line p-0.5">
          {(["pictures", "events", "similar"] as const).map((v) => (
            <button key={v} onClick={() => setView(v)} aria-pressed={view === v} className={`rounded-md px-3 py-1 ${view === v ? "bg-accent font-semibold text-accent-ink" : "hover:bg-ink/5"}`}>
              {v === "pictures" ? t("Pictures") : v === "events" ? `${t("Events")}${events?.length ? ` (${count(events.length)})` : ""}` : `${t("Similar shots")}${similar?.total ? ` (${count(similar.total)})` : ""}`}
            </button>
          ))}
        </div>
      </div>
      {view === "events" && <Events events={events} onOpen={onOpenEvent} />}
      {view === "similar" && <Similar page={similar} onMore={moreSimilar} onOpen={(item) => commands.revealInExplorer(folder.id, item.rel_path)} />}
      <div ref={scroller} className={`min-h-0 flex-1 overflow-y-auto ${view !== "pictures" ? "hidden" : ""}`} style={{ padding: `0 ${GAP}px` }}>
        {total === 0 && !busy && (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-soft">
            <p>{t(folder.missing ? "This folder is not there right now." : "No pictures are catalogued in this folder yet.")}</p>
            {!folder.missing && (
              <button onClick={onScan} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
                {t("Scan now")}
              </button>
            )}
          </div>
        )}
        <div style={{ height: virtual.getTotalSize(), position: "relative" }}>
          {items.map((row) => (
            <div key={row.key} className="absolute left-0 flex" style={{ top: row.start, gap: GAP, height: tile + CAPTION }}>
              {Array.from({ length: columns }, (_, c) => {
                const index = row.index * columns + c;
                if (index >= (total ?? 0)) return null;
                const item = pages.get(Math.floor(index / PAGE))?.[index % PAGE];
                return <Tile key={index} item={item} size={tile} onOpen={() => item && commands.revealInExplorer(folder.id, item.rel_path)} />;
              })}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}

/** The folder's events, newest first. An event opens in Search, as its pictures in the
 *  order they were taken. */
function Events({ events, onOpen }: { events: EventInfo[] | null; onOpen: (key: string) => void }) {
  if (!events) return null;
  if (events.length === 0)
    return (
      <p className="mx-auto max-w-xl p-8 text-center text-soft">
        {t("No events in this folder yet. An event is four or more pictures taken within a few hours of each other, so it needs pictures that carry the date they were taken. Events are made at the end of a scan.")}
      </p>
    );
  return (
    <div className="grid min-h-0 flex-1 content-start gap-3 overflow-y-auto p-4" style={{ gridTemplateColumns: "repeat(auto-fill, minmax(260px, 1fr))" }}>
      {events.map((e) => (
        <button key={e.event_id} onClick={() => onOpen(`${e.folder_id}:${e.event_id}`)} className="flex flex-col overflow-hidden rounded-lg border border-line bg-panel text-left outline-accent hover:border-accent focus-visible:outline-2">
          {e.cover && <img src={convertFileSrc(e.cover)} alt="" loading="lazy" draggable={false} className="h-40 w-full object-cover" />}
          <span className="px-3 pt-2 font-semibold">{said(e.title)}</span>
          <span className="px-3 pb-3 text-sm text-soft">{said(e.summary)}</span>
        </button>
      ))}
    </div>
  );
}

/** The folder's sets of similar shots, the newest first: pictures taken moments apart that
 *  look alike. Each set is one row, in the order taken. Nothing is deleted here. */
function Similar({ page, onMore, onOpen }: { page: SimilarPage | null; onMore: () => void; onOpen: (item: Item) => void }) {
  if (!page) return null;
  if (page.total === 0)
    return (
      <p className="mx-auto max-w-xl p-8 text-center text-soft">
        {t("No similar shots in this folder yet. A set is two or more pictures taken within two minutes of each other that look alike: a burst, or the same scene photographed again. It needs pictures that carry the date they were taken, and it is made at the end of a scan, after the step that finds the objects.")}
      </p>
    );
  return (
    <div className="min-h-0 flex-1 overflow-y-auto p-4">
      <p className="mb-3 text-soft">
        {t("{sets} sets with {n} pictures: taken within two minutes of each other and alike. Double-click a picture to show its file. Smriti never deletes pictures.", { sets: count(page.total), n: count(page.pictures) })}
      </p>
      <div className="flex flex-col gap-3">
        {page.sets.map((set) => (
          <section key={set.id} className="rounded-lg border border-line bg-panel p-3">
            <h3 className="mb-2 text-soft">
              <b className="font-semibold text-ink">{t("{n} pictures", { n: count(set.items.length) })}</b> · {when(set.items[0]?.taken_at ?? null)}
              {set.items[0]?.place ? ` · ${set.items[0].place}` : ""}
            </h3>
            <div className="flex flex-wrap" style={{ gap: GAP }}>
              {set.items.map((item) => (
                <Tile key={item.asset_id} item={item} size={148} onOpen={() => onOpen(item)} named />
              ))}
            </div>
          </section>
        ))}
      </div>
      {page.sets.length < page.total && (
        <button onClick={onMore} className="mt-3 rounded-md border border-line px-3 py-1.5 hover:bg-ink/5">
          {t("Show more ({n} sets left)", { n: count(page.total - page.sets.length) })}
        </button>
      )}
    </div>
  );
}

function Tile({ item, size, onOpen, named }: { item: Item | undefined; size: number; onOpen: () => void; named?: boolean }) {
  if (!item) return <div className="rounded bg-ink/5" style={{ width: size, height: size }} />;
  const caption = [day(item.taken_at), item.place].filter(Boolean).join(" · ");
  const name = item.rel_path.slice(item.rel_path.lastIndexOf("/") + 1);
  return (
    <figure className="m-0" style={{ width: size }}>
      <button
        onDoubleClick={onOpen}
        title={`${item.rel_path}\n${item.width} × ${item.height}${item.copies > 1 ? `\n${t("{n} copies in this folder", { n: item.copies })}` : ""}\n${t("Double-click to show the file")}`}
        className="relative block overflow-hidden rounded bg-ink/5 outline-accent focus-visible:outline-2"
        style={{ width: size, height: size }}
      >
        <img src={convertFileSrc(item.thumb)} alt={name} loading="lazy" decoding="async" draggable={false} className="h-full w-full object-cover" />
        {item.copies > 1 && <span className="absolute right-1 top-1 rounded bg-black/60 px-1.5 text-xs text-white">{count(item.copies)}</span>}
      </button>
      <figcaption className="truncate text-xs text-soft" style={{ height: CAPTION, lineHeight: `${CAPTION}px` }}>
        {named ? name : caption || name}
      </figcaption>
    </figure>
  );
}
