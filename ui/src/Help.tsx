import { type ReactNode, useEffect, useMemo, useRef, useState } from "react";
// The manual is one file, read here and by anyone who opens the repository or the website.
import manualBn from "../../docs/USER_MANUAL.bn.md?raw";
import manual from "../../docs/USER_MANUAL.md?raw";
import { language, t } from "./i18n";

type Block = { kind: "heading" | "text"; text: string } | { kind: "list"; ordered: boolean; items: string[] } | { kind: "table"; rows: string[][] };
type Section = { id: string; title: string; blocks: Block[]; plain: string };

/** A heading as the name a link or the F1 key asks for. */
export const anchor = (title: string) => title.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");

/** The manual's own small Markdown: headings, paragraphs, lists, tables, bold and italic. */
function parse(source: string): Section[] {
  const sections: Section[] = [];
  let current: Section = { id: "top", title: "", blocks: [], plain: "" };
  const lines = source.replace(/\r\n/g, "\n").split("\n");
  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    if (line.startsWith("# ")) continue; // the title is drawn by the screen
    if (line.startsWith("## ")) {
      if (current.title || current.blocks.length) sections.push(current);
      // A heading may name its own id, `## শিরোনাম {#folders}`, so that a translation keeps
      // the ids F1 asks for.
      const named = line.slice(3).trim().match(/^(.*?)\s*\{#([\w-]+)\}$/);
      const title = named ? named[1] : line.slice(3).trim();
      current = { id: named ? named[2] : anchor(title), title, blocks: [], plain: title };
    } else if (line.startsWith("### ")) {
      current.blocks.push({ kind: "heading", text: line.slice(4).trim() });
    } else if (/^(- |\d+\. )/.test(line)) {
      const ordered = /^\d/.test(line);
      const items: string[] = [];
      for (; i < lines.length && /^(- |\d+\. )/.test(lines[i]); i++) items.push(lines[i].replace(/^(- |\d+\. )/, ""));
      i--;
      current.blocks.push({ kind: "list", ordered, items });
    } else if (line.startsWith("|")) {
      const rows: string[][] = [];
      for (; i < lines.length && lines[i].startsWith("|"); i++) {
        const cells = lines[i].split("|").slice(1, -1).map((c) => c.trim());
        if (!cells.every((c) => /^-+$/.test(c))) rows.push(cells);
      }
      i--;
      current.blocks.push({ kind: "table", rows });
    } else if (line.trim()) {
      current.blocks.push({ kind: "text", text: line.trim() });
    }
  }
  sections.push(current);
  for (const s of sections) {
    s.plain = [s.title, ...s.blocks.map((b) => (b.kind === "list" ? b.items.join(" ") : b.kind === "table" ? b.rows.flat().join(" ") : b.text))].join(" ").replace(/\*/g, "").toLowerCase();
  }
  return sections;
}

function inline(text: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/).map((part, i) =>
    part.startsWith("**") ? (
      <strong key={i} className="font-semibold">
        {part.slice(2, -2)}
      </strong>
    ) : part.startsWith("*") && part.length > 2 ? (
      <em key={i}>{part.slice(1, -1)}</em>
    ) : (
      part
    ),
  );
}

function BlockView({ block }: { block: Block }) {
  if (block.kind !== "list" && block.kind !== "table") {
    return block.kind === "heading" ? <h3 className="mt-5 text-base font-semibold">{inline(block.text)}</h3> : <p className="mt-3 leading-relaxed">{inline(block.text)}</p>;
  }
  if (block.kind === "list") {
    const List = block.ordered ? "ol" : "ul";
    return (
      <List className={`mt-3 flex flex-col gap-1.5 pl-6 leading-relaxed ${block.ordered ? "list-decimal" : "list-disc"}`}>
        {block.items.map((item, i) => (
          <li key={i}>{inline(item)}</li>
        ))}
      </List>
    );
  }
  const [head, ...body] = block.rows;
  return (
    <table className="mt-3 w-full border-collapse text-left">
      <thead>
        <tr>
          {head.map((c, i) => (
            <th key={i} className="border-b border-line py-1.5 pr-4 font-semibold">
              {inline(c)}
            </th>
          ))}
        </tr>
      </thead>
      <tbody>
        {body.map((row, r) => (
          <tr key={r}>
            {row.map((c, i) => (
              <td key={i} className="border-b border-line py-1.5 pr-4 align-top">
                {inline(c)}
              </td>
            ))}
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** The user manual, with its contents at the side and a box to look for a word in it. */
export default function Help({ section }: { section: { id: string; asked: number } | null }) {
  // The manual follows the language of the interface, chosen in the header.
  const bn = language() === "bn";
  const sections = useMemo(() => parse(bn ? manualBn : manual), [bn]);
  const [wanted, setWanted] = useState("");
  const page = useRef<HTMLDivElement>(null);
  const words = wanted.toLowerCase().split(/\s+/).filter(Boolean);
  const shown = words.length ? sections.filter((s) => words.every((w) => s.plain.includes(w))) : sections;

  const go = (id: string) => page.current?.querySelector(`#help-${id}`)?.scrollIntoView({ block: "start" });
  // F1 on another screen opens the part about that screen.
  useEffect(() => {
    if (section) {
      setWanted("");
      requestAnimationFrame(() => go(section.id));
    }
  }, [section]);

  return (
    <div className="flex h-full min-h-0">
      <nav aria-label={t("Contents of the help")} className="flex w-64 shrink-0 flex-col gap-3 overflow-y-auto border-r border-line bg-panel p-4">
        <input
          value={wanted}
          onChange={(e) => setWanted(e.target.value)}
          placeholder={t("Look for a word in the help")}
          aria-label={t("Look for a word in the help")}
          className="selectable rounded-md border border-line bg-panel px-3 py-1.5 outline-accent focus:outline-2"
        />
        <ul className="flex flex-col gap-0.5">
          {shown
            .filter((s) => s.title)
            .map((s) => (
              <li key={s.id}>
                <button onClick={() => go(s.id)} className="w-full rounded-md px-2 py-1 text-left text-soft hover:bg-ink/5 hover:text-ink">
                  {s.title}
                </button>
              </li>
            ))}
        </ul>
        {words.length > 0 && shown.length === 0 && <p className="text-soft">{t("No part of the help has these words.")}</p>}
      </nav>
      <div ref={page} className="selectable min-h-0 flex-1 overflow-y-auto">
        <article className="mx-auto max-w-3xl p-6 pb-16">
          <h1 className="text-xl font-semibold">{t("Help")}</h1>
          {shown.map((s) => (
            <section key={s.id} id={`help-${s.id}`} className="scroll-mt-2">
              {s.title && <h2 className="mt-8 border-b border-line pb-1 text-lg font-semibold">{s.title}</h2>}
              {s.blocks.map((b, i) => (
                <BlockView key={i} block={b} />
              ))}
            </section>
          ))}
        </article>
      </div>
    </div>
  );
}
