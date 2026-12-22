import { getVersion } from "@tauri-apps/api/app";
import { Channel } from "@tauri-apps/api/core";
import { listen } from "@tauri-apps/api/event";
import { useCallback, useEffect, useRef, useState } from "react";
import { commands, type Folder_Serialize as Folder, type Progress_Serialize as Progress, type Settings_Serialize as Settings } from "./bindings";
import Folders from "./Folders";
import { active, stagePercent } from "./format";
import { digits } from "./i18n";
import Gallery from "./Gallery";
import Help from "./Help";
import { setLanguage, t, useLanguage, said } from "./i18n";
import icon from "./icon.png";
import logo from "./korpustech-logo.png";
import { useModels } from "./Models";
import Search from "./Search";
import SettingsScreen from "./Settings";
import Welcome from "./Welcome";

type Screen = "search" | "gallery" | "folders" | "settings" | "help" | "welcome";
/** The part of the manual that F1 opens on each screen. */
const HELP_FOR: Record<Screen, string> = { search: "searching-by-text", gallery: "gallery", folders: "folders", settings: "settings", help: "", welcome: "the-first-start" };

export default function App() {
  const lang = useLanguage();
  const [version, setVersion] = useState("");
  useEffect(() => {
    getVersion().then(setVersion).catch(() => {});
  }, []);
  const [screen, setScreen] = useState<Screen>("search");
  const [eventToOpen, setEventToOpen] = useState<string | null>(null); // an event chosen in the Gallery
  const [folders, setFolders] = useState<Folder[] | null>(null);
  const [settings, setSettings] = useState<Settings | null>(null);
  const [progress, setProgress] = useState<Record<string, Progress>>({});
  // Bumped when a folder's index changed, so its gallery and counts are read again.
  const [versions, setVersions] = useState<Record<string, number>>({});
  const [problem, setProblem] = useState<string | null>(null);
  const [helpSection, setHelpSection] = useState<{ id: string; asked: number } | null>(null);
  const lastBump = useRef<Record<string, number>>({});
  // Folders that changed on disk while a run was going: scanned again when it ends.
  const changedMeanwhile = useRef<Record<string, boolean>>({});
  // Folders waiting for the check made when the app opens: one is scanned at a time.
  const toCheck = useRef<string[]>([]);
  const checkedAtStart = useRef(false);
  const progressNow = useRef(progress);
  progressNow.current = progress;
  const models = useModels();

  const bump = useCallback((id: string) => setVersions((v) => ({ ...v, [id]: (v[id] ?? 0) + 1 })), []);
  const refreshFolders = useCallback(() => commands.listFolders().then(setFolders).catch((e) => setProblem(String(e))), []);

  useEffect(() => {
    refreshFolders();
    commands.getSettings().then(setSettings);
    commands.indexingStatus().then((all) => setProgress(Object.fromEntries(all.map((p) => [p.folder_id, p]))));
  }, [refreshFolders]);

  // With no folder yet, the Folders screen is where the user starts; on a first start, with
  // the models still to download, the welcome screen comes before it.
  const greeted = useRef(false);
  const modelsKnown = models.models !== null;
  useEffect(() => {
    if (!folders || !modelsKnown || folders.length > 0) return;
    const first = !greeted.current && (models.models?.missing_bytes ?? 0) > 0 && !localStorage.getItem("welcomed");
    greeted.current = true;
    setScreen((now) => (first ? "welcome" : now === "welcome" ? now : "folders"));
  }, [folders, modelsKnown]);

  const selected = folders?.find((f) => f.id === settings?.selected_folder) ?? folders?.[0] ?? null;

  const select = useCallback(
    (id: string) => {
      if (settings) commands.setSettings({ ...settings, selected_folder: id }).then(setSettings);
    },
    [settings],
  );

  const scan = useCallback(
    (id: string, overLimit = false, auto = false) => {
      const channel = new Channel<Progress>();
      channel.onmessage = (p) => {
        setProgress((all) => ({ ...all, [id]: p }));
        const now = Date.now();
        if (!active(p)) {
          bump(id);
          refreshFolders();
          models.refresh();
          // The folder changed while this run was reading it: look once more. Not after a
          // run the user stopped or one that failed.
          if (changedMeanwhile.current[id] && p.state === "done") {
            delete changedMeanwhile.current[id];
            setTimeout(() => scanNow.current(id, false, true), 0);
          } else {
            setTimeout(() => checkNext.current(id), 0);
          }
        } else if (now - (lastBump.current[id] ?? 0) > 3000) {
          // While a scan runs, show what it has added so far every few seconds.
          lastBump.current[id] = now;
          bump(id);
        }
      };
      commands.startIndexing(id, overLimit, auto, channel).catch((e) => {
        // A scan the app started by itself fails quietly: the user did not ask for it.
        if (!auto) setProblem(String(e));
        else checkNext.current(id);
      });
    },
    [bump, refreshFolders, models.refresh],
  );
  const scanNow = useRef(scan);
  scanNow.current = scan;

  // Pictures added, changed or deleted while the app was closed (or while watching was
  // off) are found by a scan. Each folder is checked once, one after another; a folder with
  // nothing new is done in a moment.
  const checkNext = useRef((_ended?: string) => {});
  checkNext.current = (ended) => {
    // The run that has just ended may still be shown as running here.
    if (Object.values(progressNow.current).some((p) => p.folder_id !== ended && active(p))) return;
    const id = toCheck.current.shift();
    if (id) scanNow.current(id, false, true);
  };
  const checkAll = useCallback((list: Folder[]) => {
    toCheck.current = list.filter((f) => !f.missing).map((f) => f.id);
    checkNext.current();
  }, []);
  useEffect(() => {
    if (checkedAtStart.current || !folders || !settings) return;
    checkedAtStart.current = true;
    if (settings.watch_folders) checkAll(folders);
  }, [folders, settings, checkAll]);

  // Folders added while the models were still arriving have only their pictures listed. When
  // the download ends they are scanned again, which prepares them for search.
  const downloadState = models.download?.state;
  const wasDownloading = useRef(false);
  useEffect(() => {
    if (downloadState === "running") wasDownloading.current = true;
    else if (downloadState === "done" && wasDownloading.current && folders) {
      wasDownloading.current = false;
      const idle = folders.filter((f) => !f.missing && !active(progressNow.current[f.id]));
      for (const f of folders) if (active(progressNow.current[f.id])) changedMeanwhile.current[f.id] = true;
      toCheck.current = [...new Set([...toCheck.current, ...idle.map((f) => f.id)])];
      checkNext.current();
    }
  }, [downloadState, folders]);

  // The app watches the added folders. When one has changed on disk and the changes have
  // settled, it is scanned again; a scan finds new, moved, changed and deleted pictures.
  useEffect(() => {
    const changed = listen<string>("folder-changed", (e) => {
      const id = e.payload;
      if (active(progressNow.current[id])) changedMeanwhile.current[id] = true;
      else scanNow.current(id, false, true);
    });
    const list = listen("folders-changed", () => refreshFolders());
    return () => {
      changed.then((stop) => stop());
      list.then((stop) => stop());
    };
  }, [refreshFolders]);

  // Build an embedding space from an API in a folder: a run like a scan, with its own stage.
  const buildSpace = useCallback(
    (id: string, space: string, overLimit: boolean) => {
      const channel = new Channel<Progress>();
      channel.onmessage = (p) => {
        setProgress((all) => ({ ...all, [id]: p }));
        if (!active(p)) bump(id);
      };
      commands.buildSpace(id, space, overLimit, channel).catch((e) => setProblem(String(e)));
    },
    [bump],
  );

  // F1 opens the help at the part about the screen in front.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "F1") return;
      e.preventDefault();
      setScreen((now) => {
        if (now !== "help") setHelpSection({ id: HELP_FOR[now], asked: Date.now() });
        return "help";
      });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!folders || !settings) return null;

  const tab = (name: Screen, label: string) => (
    <button
      onClick={() => setScreen(name)}
      className={`rounded-md px-3 py-1.5 ${screen === name ? "bg-ink/10 font-semibold" : "text-soft hover:bg-ink/5"}`}
      aria-current={screen === name ? "page" : undefined}
    >
      {label}
    </button>
  );
  const running = Object.values(progress).filter(active);

  return (
    <div className="flex h-full flex-col">
      <header className="flex items-center gap-4 border-b border-line bg-panel px-4 py-2">
        <div className="flex items-center gap-2 text-lg font-semibold tracking-tight">
          <img src={icon} alt="" width={28} height={28} />
          <span>
            স্মৃতি <span className="font-normal text-soft">Smriti</span>
          </span>
        </div>
        <nav className="flex gap-1">
          {tab("search", t("Search"))}
          {tab("gallery", t("Gallery"))}
          {tab("folders", t("Folders"))}
          {tab("settings", t("Settings"))}
          <span title={t("F1 opens the help on any screen")}>{tab("help", t("Help"))}</span>
        </nav>
        <div className="flex-1" />
        {running.length > 0 && (
          <button onClick={() => setScreen("folders")} title={t("Open the Folders screen")} className="flex items-center gap-2 text-soft hover:text-ink">
            <span>
              {t(running.every((p) => p.stage === "space") ? "Building a space in {folders}" : running.every((p) => p.scanning) ? "Checking {folders}" : "Indexing {folders}", {
                folders: running.map((p) => folders.find((f) => f.id === p.folder_id)?.display_name).join(", "),
              })}
              {toCheck.current.length > 0 ? t(", {n} more to check", { n: toCheck.current.length }) : ""}
            </span>
            {(() => {
              const { percent, known } = stagePercent(running[0]);
              return (
                <span className="flex items-center gap-2">
                  <span className="block h-1.5 w-32 overflow-hidden rounded bg-ink/10" role="progressbar" aria-label={t("Scan progress")} aria-valuemin={0} aria-valuemax={100} aria-valuenow={known ? Math.round(percent) : undefined}>
                    <span className={`block h-full bg-accent ${known ? "" : "animate-pulse opacity-50"}`} style={{ width: `${known ? percent : 100}%` }} />
                  </span>
                  <span className="w-9 text-right tabular-nums">{known ? `${digits(Math.round(percent))}%` : ""}</span>
                </span>
              );
            })()}
          </button>
        )}
        {folders.length > 0 && screen === "gallery" && (
          <label className="flex items-center gap-2 text-soft">
            {t("Folder")}
            <select
              value={selected?.id ?? ""}
              onChange={(e) => select(e.target.value)}
              className="max-w-64 rounded-md border border-line bg-panel px-2 py-1.5 text-ink"
            >
              {folders.map((f) => (
                <option key={f.id} value={f.id}>
                  {f.display_name}
                  {f.missing ? t(" (not found)") : ""}
                </option>
              ))}
            </select>
          </label>
        )}
        {/* Always in sight, each language in its own script, so nobody is left with a screen they cannot read. */}
        <div role="group" aria-label={t("Language")} className="flex gap-0.5 rounded-lg border border-line p-0.5">
          {(["bn", "en"] as const).map((l) => (
            <button key={l} lang={l} onClick={() => setLanguage(l)} aria-pressed={lang === l} className={`rounded-md px-2.5 py-1 ${lang === l ? "bg-accent font-semibold text-accent-ink" : "text-soft hover:bg-ink/5"}`}>
              {l === "bn" ? "বাংলা" : "English"}
            </button>
          ))}
        </div>
      </header>

      {problem && (
        <div role="alert" className="selectable flex items-start gap-3 border-b border-line bg-bad/10 px-4 py-2 text-bad">
          <span className="flex-1">{said(problem)}</span>
          <button onClick={() => setProblem(null)} className="font-semibold">
            {t("Dismiss")}
          </button>
        </div>
      )}

      <main className="min-h-0 flex-1">
        {/* Search stays mounted, so a query and its results survive a visit to another screen. */}
        <Search folders={folders} models={models} visible={screen === "search"} versions={versions} openEvent={eventToOpen} onEventOpened={() => setEventToOpen(null)} />
        {screen === "gallery" &&
          (selected ? (
            <Gallery key={selected.id} folder={selected} version={versions[selected.id] ?? 0} progress={progress[selected.id]}
              onScan={() => scan(selected.id)}
              onOpenEvent={(key) => {
                setEventToOpen(key);
                setScreen("search");
              }}
            />
          ) : (
            <Empty onGo={() => setScreen("folders")} />
          ))}
        {screen === "folders" && (
          <Folders
            folders={folders}
            selected={selected?.id ?? null}
            progress={progress}
            versions={versions}
            onChanged={refreshFolders}
            // Thumbnails are files in the index: results on screen are read again from the new place.
            onIndexesMoved={() => folders.forEach((f) => bump(f.id))}
            onSelect={(id) => {
              select(id);
              setScreen("gallery");
            }}
            onScan={scan}
            onProblem={setProblem}
            models={models}
            watching={settings.watch_folders}
            onWatching={(on) =>
              commands.setSettings({ ...settings, watch_folders: on }).then((s) => {
                setSettings(s);
                if (on) checkAll(folders);
                else toCheck.current = [];
              })
            }
          />
        )}
        {screen === "welcome" && (
          <Welcome
            models={models}
            settings={settings}
            onSettings={(s) => commands.setSettings(s).then(setSettings).then(models.refresh)}
            onAdded={(id) => {
              localStorage.setItem("welcomed", "1");
              refreshFolders();
              scan(id);
              setScreen("folders");
            }}
            onLater={() => {
              localStorage.setItem("welcomed", "1");
              setScreen("folders");
            }}
            onProblem={setProblem}
          />
        )}
        {screen === "help" && <Help section={helpSection} />}
        {screen === "settings" && <SettingsScreen folders={folders} progress={progress} onBuildSpace={buildSpace} settings={settings} models={models} onChange={(s) => commands.setSettings(s).then(setSettings).then(models.refresh)} />}
      </main>

      {/* Required on every screen: it lives in the frame, outside <main>. */}
      {/* The name and version on the left, as in Dobhashi; Powered by KorpusTech in the middle. */}
      <footer className="grid grid-cols-[1fr_auto_1fr] items-center border-t border-line bg-panel px-4 py-1.5 text-sm text-soft">
        <span className="justify-self-start text-xs">{version && (lang === "bn" ? `স্মৃতি ${digits(version)}` : `Smriti ${version}`)}</span>
        <span>
        Powered by{" "}
        <button
          onClick={() => commands.openKorpustech().catch((e) => setProblem(String(e)))}
          title={t("Open korpustech.com in the browser")}
          className="inline-block rounded align-middle focus-visible:outline-2 focus-visible:outline-accent"
        >
          <img src={logo} alt="KorpusTech" width={120} height={24} draggable={false} />
        </button>
        </span>
        <span />
      </footer>
    </div>
  );
}

function Empty({ onGo }: { onGo: () => void }) {
  return (
    <div className="flex h-full flex-col items-center justify-center gap-3 text-soft">
      <p>{t("No folder is added yet.")}</p>
      <button onClick={onGo} className="rounded-md bg-accent px-4 py-2 font-semibold text-accent-ink">
        {t("Add a folder")}
      </button>
    </div>
  );
}
