"use client";

import { AnimatePresence, motion } from "framer-motion";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { Suspense, useCallback, useEffect, useRef, useState } from "react";
import type { DrawerTarget } from "@/components/AnimeDrawer";
import { AnimeDrawer } from "@/components/AnimeDrawer";
import { CharacterParade } from "@/components/CharacterParade";
import { FilterBar } from "@/components/FilterBar";
import { ForYou } from "@/components/ForYou";
import { Mascot } from "@/components/Mascot";
import { Petals } from "@/components/Petals";
import { SceneCard } from "@/components/SceneCard";
import { SearchBar } from "@/components/SearchBar";
import type { AnimeSummary, Facets, Filters, SearchInput, SearchResponse } from "@/lib/api";
import { getAnime, getFacets, search } from "@/lib/api";
import { track } from "@/lib/events";
import { useLikes } from "@/lib/likes";
import { moodFor } from "@/lib/mascot";

const FILTER_KEYS = ["genre", "format", "kind", "year_min", "year_max", "per_anime"] as const;
const NUMERIC = new Set(["year_min", "year_max", "per_anime"]);

function filtersFrom(params: URLSearchParams): Filters {
  const f: Record<string, string | number> = {};
  for (const key of FILTER_KEYS) {
    const v = params.get(key);
    if (v !== null && v !== "") f[key] = NUMERIC.has(key) ? Number(v) : v;
  }
  return f as Filters;
}

function describe(input: SearchInput | null): string {
  if (!input) return "";
  if (input.mode === "text") return `“${input.q}”`;
  if (input.mode === "image") return `your screenshot (${input.file.name || "pasted image"})`;
  return input.label;
}

function Kagami() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();
  const urlQuery = params.get("q") ?? "";
  const [filters, setFilters] = useState<Filters>(() => filtersFrom(params));
  const [input, setInput] = useState<SearchInput | null>(urlQuery ? { mode: "text", q: urlQuery } : null);
  const [result, setResult] = useState<SearchResponse | null>(null);
  const [facets, setFacets] = useState<Facets | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<DrawerTarget | null>(null);
  const { likes, toggle, isLiked } = useLikes();
  const [refresh, setRefresh] = useState(0);
  const openAnime = useCallback((anime: AnimeSummary) => setOpen({ anime }), []);
  const closeDrawer = useCallback(() => {
    setOpen(null);
    setRefresh((n) => n + 1);
  }, []);
  const [justLiked, setJustLiked] = useState(false);
  const likedTimer = useRef<ReturnType<typeof setTimeout>>(undefined);
  const toggleLike = useCallback(
    (anime: AnimeSummary) => {
      const liking = !isLiked(anime.anime_id);
      track({ type: liking ? "like" : "unlike", surface: "drawer", anime_id: anime.anime_id });
      toggle(anime);
      clearTimeout(likedTimer.current);
      setJustLiked(liking);
      if (liking) likedTimer.current = setTimeout(() => setJustLiked(false), 2400);
    },
    [isLiked, toggle],
  );
  const pickCharacter = useCallback((animeId: number) => {
    getAnime(animeId)
      .then((d) => setOpen({ anime: d.anime }))
      .catch((e: Error) => setError(e.message));
  }, []);
  const abort = useRef<AbortController | null>(null);

  useEffect(() => {
    getFacets()
      .then(setFacets)
      .catch(() => setError("Can't reach the Kagami API. Is `uvicorn kagami.api:app --port 8080` running?"));
  }, []);

  // keep text queries and filters in the URL so searches can be shared
  useEffect(() => {
    const p = new URLSearchParams();
    if (input?.mode === "text") p.set("q", input.q);
    for (const [k, v] of Object.entries(filters)) if (v !== undefined && v !== "") p.set(k, String(v));
    const qs = p.toString();
    router.replace(qs ? `${pathname}?${qs}` : pathname, { scroll: false });
  }, [input, filters, pathname, router]);

  useEffect(() => {
    abort.current?.abort();
    if (!input) {
      setBusy(false);
      return;
    }
    const ctl = new AbortController();
    abort.current = ctl;
    setBusy(true);
    setError(null);
    search(input, filters, ctl.signal)
      .then((r) => {
        setResult(r);
        track({ type: "search", surface: "search", mode: r.mode, query: r.query ?? undefined, results: r.count });
      })
      .catch((e: Error) => {
        if (e.name === "AbortError") return;
        setResult(null); // don't show the previous search's scenes under the failed one
        setError(e.message);
      })
      .finally(() => ctl.signal.aborted || setBusy(false));
    return () => ctl.abort();
  }, [input, filters]);

  const similar = useCallback((sceneId: string, label: string) => {
    setOpen(null);
    setInput({ mode: "similar", sceneId, label: `scenes like ${label}` });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }, []);

  const hero = !input;
  const { mood, line } = moodFor({ busy, error, count: result?.count ?? null, searching: !hero, justLiked });
  return (
    <main className="relative z-10 mx-auto flex min-h-dvh max-w-7xl flex-col px-4 pb-16 sm:px-8">
      <Petals />
      <motion.header layout className={`flex flex-col items-center text-center ${hero ? "pt-[18vh]" : "pt-8"}`}>
        <motion.button
          layout
          onClick={() => {
            setInput(null);
            setError(null);
            setResult(null);
          }}
          className="group flex items-baseline gap-3"
        >
          <span
            className={`bg-linear-160 from-white via-sakura to-dusk bg-clip-text font-jp font-black text-transparent ${
              hero ? "text-7xl sm:text-8xl" : "text-4xl"
            }`}
          >
            鏡
          </span>
          <span className={`font-semibold tracking-[0.3em] text-moon/90 ${hero ? "text-2xl" : "text-lg"}`}>KAGAMI</span>
        </motion.button>
        {hero && (
          <motion.p initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-3 max-w-xl text-moon/60">
            Find the anime behind a scene. Describe it in words, or drop a screenshot and the mirror shows you where it came from.
          </motion.p>
        )}
      </motion.header>

      <motion.div layout className={`relative mx-auto w-full max-w-3xl ${hero ? "mt-36 lg:mt-10" : "mt-20 lg:mt-6"}`}>
        {/* Kagami peeks over the search bar on small screens and stands beside it on wide ones */}
        <div className="absolute bottom-full right-3 -mb-4 sm:right-6 lg:bottom-[-14px] lg:left-full lg:right-auto lg:mb-0 lg:ml-3">
          <Mascot mood={mood} line={line} size={hero ? 128 : 76} />
        </div>
        <div className="relative z-10">
          <SearchBar
            initialQuery={input?.mode === "text" ? input.q : ""}
            busy={busy}
            onText={(q) => setInput({ mode: "text", q })}
            onImage={(file) => setInput({ mode: "image", file })}
          />
        </div>
      </motion.div>

      {!hero && (
        <div className="mt-6 flex flex-col gap-3 border-b border-white/5 pb-4 sm:flex-row sm:items-center sm:justify-between">
          <p className="text-sm text-moon/60" aria-live="polite">
            {busy ? "Looking into the mirror…" : result ? `${result.count} scenes for ${describe(input)}` : null}
          </p>
          {!busy && result?.rewrites?.length ? (
            <p className="text-xs text-moon/40" title="Rewritten by Amazon Nova and searched together with your words">
              ✦ also searched: {result.rewrites.join(" · ")}
            </p>
          ) : null}
          <FilterBar facets={facets} filters={filters} onChange={setFilters} />
        </div>
      )}

      {error && (
        <p role="alert" className="mx-auto mt-6 max-w-3xl rounded-lg border border-sakura-deep/40 bg-sakura-deep/10 px-4 py-3 text-sm">
          {error}
        </p>
      )}

      {!hero && result && (
        <motion.section
          className={`mt-6 grid auto-rows-[120px] grid-flow-dense grid-cols-2 gap-3 sm:auto-rows-[110px] sm:grid-cols-4 lg:grid-cols-6 ${
            busy ? "opacity-50" : ""
          }`}
        >
          <AnimatePresence mode="popLayout">
            {result.results.map((hit, i) => (
              <SceneCard key={hit.scene_id} hit={hit} index={i} topScore={result.results[0]?.score ?? 1} onOpen={(h) => {
                  track({ type: "click", surface: "search", anime_id: h.anime.anime_id, position: i });
                  setOpen({ anime: h.anime, image: h.image_url });
                }} onSimilar={(h) => similar(h.scene_id, h.anime.title)} />
            ))}
          </AnimatePresence>
        </motion.section>
      )}
      {hero && <CharacterParade onPick={pickCharacter} />}
      {hero && <ForYou likes={likes} onOpen={openAnime} isLiked={isLiked} refresh={refresh} paused={open !== null} />}

      {!hero && result?.count === 0 && !busy && (
        <p className="mt-16 text-center text-moon/50">Nothing matches those filters. Try clearing some.</p>
      )}

      <footer className="mt-auto pt-16 text-center text-xs text-moon/30">
        Metadata, key art and character art from AniList · Kagami the mirror spirit is original · trailer frames from YouTube · SigLIP embeddings · ratings from the User
        Animelist Dataset (CC BY 4.0)
      </footer>
      <AnimeDrawer
        target={open}
        onClose={closeDrawer}
        onSimilar={similar}
        onOpenAnime={openAnime}
        liked={open ? isLiked(open.anime.anime_id) : false}
        onToggleLike={toggleLike}
        isLiked={isLiked}
      />
    </main>
  );
}

export default function Page() {
  return (
    <Suspense>
      <Kagami />
    </Suspense>
  );
}
