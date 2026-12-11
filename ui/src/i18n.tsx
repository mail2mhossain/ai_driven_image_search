import { Fragment, type ReactNode, useSyncExternalStore } from "react";
import { bn, bnPatterns } from "./bn";

/** The interface's languages. The texts in the code are the English ones; `bn.ts` holds the
 *  Bengali for each. A text with no Bengali yet is shown in English. */
export type Language = "bn" | "en";

let current: Language = localStorage.getItem("language") === "en" ? "en" : "bn";
const listeners = new Set<() => void>();
document.documentElement.lang = current;

export const language = () => current;

export function setLanguage(next: Language) {
  if (next === current) return;
  current = next;
  localStorage.setItem("language", next);
  document.documentElement.lang = next;
  listeners.forEach((f) => f());
}

/** The language, for a component that must be drawn again when it changes. The frame of the
 *  app uses it, and everything inside the frame is drawn again with it. */
export function useLanguage(): Language {
  return useSyncExternalStore(
    (f) => {
      listeners.add(f);
      return () => listeners.delete(f);
    },
    () => current,
  );
}

const BN_DIGITS = "০১২৩৪৫৬৭৮৯";
/** Digits as the language writes them: ২০ in Bengali, 20 in English. */
export const digits = (s: string | number) => (current === "bn" ? String(s).replace(/[0-9]/g, (d) => BN_DIGITS[Number(d)]) : String(s));

type Values = Record<string, string | number | null | undefined>;
const fill = (s: string, values?: Values) => (values ? s.replace(/\{(\w+)\}/g, (_, k) => (typeof values[k] === "number" ? digits(values[k]) : String(values[k] ?? ""))) : s);

/** A text of the interface in the language chosen. `{name}` in it is replaced by the value
 *  of that name; a number is written with the language's digits. */
export function t(text: string, values?: Values): string {
  return fill(current === "bn" ? (bn[text] ?? text) : text, values);
}

/** Like `t`, for a text with parts that are not plain text: `{name}` becomes that part. */
export function rich(text: string, parts: Record<string, ReactNode>): ReactNode {
  const s = current === "bn" ? (bn[text] ?? text) : text;
  return s.split(/\{(\w+)\}/).map((piece, i) => <Fragment key={i}>{i % 2 ? (typeof parts[piece] === "number" ? digits(parts[piece] as number) : parts[piece]) : piece}</Fragment>);
}

/** A message that came from the Rust side, which writes English. Known messages are put in
 *  Bengali; one that is not known stays as it came, so nothing is ever hidden. */
export function said(message: string | null | undefined): string {
  const text = message ?? "";
  if (current !== "bn" || !text) return text;
  if (bn[text]) return bn[text];
  for (const [pattern, to] of bnPatterns) {
    const m = pattern.exec(text);
    if (!m) continue;
    if (typeof to === "function") {
      const out = to(m);
      // A pattern may decline by giving the text back: the next one is tried.
      if (out !== text) return out;
      continue;
    }
    return to.replace(/\$(\d)/g, (_, n) => (/^[\d,.]+$/.test(m[Number(n)] ?? "") ? digits(m[Number(n)]) : said(m[Number(n)])));
  }
  return text;
}
