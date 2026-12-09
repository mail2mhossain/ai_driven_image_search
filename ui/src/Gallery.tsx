import { useVirtualizer } from "@tanstack/react-virtual";
import { convertFileSrc } from "@tauri-apps/api/core";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { commands, type Folder_Serialize as Folder, type GalleryItem_Serialize as Item, type Progress_Serialize as Progress } from "./bindings";
import { active, count, day } from "./format";

const PAGE = 200;
const CELL = 176; // smallest width of a tile, in CSS pixels
const GAP = 8;
const CAPTION = 22;

type Props = { folder: Folder; version: number; progress: Progress | undefined; onScan: () => void };

/** The selected folder's pictures, newest first. Only the rows on screen exist in the page,
 *  and only the pages those rows need are read, so 50,000 pictures scroll like 50. */
export default function Gallery({ folder, version, progress, onScan }: Props) {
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
  if (failed) return <p className="selectable p-6 text-bad">The gallery could not be read: {failed}</p>;

  return (
    <div className="flex h-full flex-col">
      <div className="flex items-center gap-3 px-4 py-2 text-soft">
        <span>
          <b className="font-semibold text-ink">{total == null ? "…" : count(total)}</b> pictures in {folder.display_name}
        </span>
        {busy && progress && (
          <span>
            · scanning, {count(progress.done)} of {count(progress.found)}
            {progress.scanning ? "+" : ""}
          </span>
        )}
      </div>
      <div ref={scroller} className="min-h-0 flex-1 overflow-y-auto" style={{ padding: `0 ${GAP}px` }}>
        {total === 0 && !busy && (
          <div className="flex h-full flex-col items-center justify-center gap-3 text-soft">
            <p>{folder.missing ? "This folder is not there right now." : "No pictures are catalogued in this folder yet."}</p>
            {!folder.missing && (
              <button onClick={onScan} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
                Scan now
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

function Tile({ item, size, onOpen }: { item: Item | undefined; size: number; onOpen: () => void }) {
  if (!item) return <div className="rounded bg-ink/5" style={{ width: size, height: size }} />;
  const caption = [day(item.taken_at), item.place].filter(Boolean).join(" · ");
  const name = item.rel_path.slice(item.rel_path.lastIndexOf("/") + 1);
  return (
    <figure className="m-0" style={{ width: size }}>
      <button
        onDoubleClick={onOpen}
        title={`${item.rel_path}\n${item.width} × ${item.height}${item.copies > 1 ? `\n${item.copies} copies in this folder` : ""}\nDouble-click to show the file`}
        className="relative block overflow-hidden rounded bg-ink/5 outline-accent focus-visible:outline-2"
        style={{ width: size, height: size }}
      >
        <img src={convertFileSrc(item.thumb)} alt={name} loading="lazy" decoding="async" draggable={false} className="h-full w-full object-cover" />
        {item.copies > 1 && <span className="absolute right-1 top-1 rounded bg-black/60 px-1.5 text-xs text-white">{item.copies}</span>}
      </button>
      <figcaption className="truncate text-xs text-soft" style={{ height: CAPTION, lineHeight: `${CAPTION}px` }}>
        {caption || name}
      </figcaption>
    </figure>
  );
}
