"use client";

import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useState } from "react";
import type { AnimeDetail, AnimeSummary, RecommendResponse } from "@/lib/api";
import { fansAlsoLiked, getAnime, imageUrl, KIND_LABEL, sceneLink } from "@/lib/api";
import { useCharacters } from "@/lib/characters";
import { track } from "@/lib/events";
import { PosterRow } from "./PosterRow";

/** The show to display, and the scene image that led to it (search results) if any. */
export type DrawerTarget = { anime: AnimeSummary; image?: string };

type Props = {
  target: DrawerTarget | null;
  onClose: () => void;
  onSimilar: (sceneId: string, label: string) => void;
  onOpenAnime: (anime: AnimeSummary) => void;
  liked: boolean;
  onToggleLike: (anime: AnimeSummary) => void;
  isLiked: (id: number) => boolean;
};

export function AnimeDrawer({ target, onClose, onSimilar, onOpenAnime, liked, onToggleLike, isLiked }: Props) {
  const [detail, setDetail] = useState<AnimeDetail | null>(null);
  const [fans, setFans] = useState<RecommendResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const animeId = target?.anime.anime_id;
  const cast = useCharacters(animeId === undefined ? [] : [animeId]).get(animeId ?? -1) ?? [];

  useEffect(() => {
    if (animeId === undefined) return;
    let live = true;
    setDetail(null);
    setFans(null);
    setError(null);
    getAnime(animeId)
      .then((d) => live && setDetail(d))
      .catch((e: Error) => live && setError(e.message));
    fansAlsoLiked(animeId)
      .then((r) => live && setFans(r))
      .catch(() => live && setFans(null));
    return () => {
      live = false;
    };
  }, [animeId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const a = detail?.anime;
  const hit = target;
  const hero = target?.image ? imageUrl(target.image) : (a?.banner_url ?? target?.anime.cover_url ?? null);
  return (
    <AnimatePresence>
      {hit && (
        <>
          <motion.div
            className="fixed inset-0 z-40 bg-black/60 backdrop-blur-sm"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            role="dialog"
            aria-label={hit.anime.title}
            className="fixed inset-y-0 right-0 z-50 w-full max-w-xl overflow-y-auto border-l border-white/10 bg-ink-2 shadow-2xl"
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 300, damping: 34 }}
          >
            <div className="relative aspect-video w-full overflow-hidden bg-white/5">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              {hero && <img src={hero} alt="" className="h-full w-full object-cover" />}
              <div className="absolute inset-0 bg-gradient-to-t from-ink-2 to-transparent" />
              <button
                onClick={onClose}
                className="absolute right-3 top-3 rounded-full bg-ink/70 px-3 py-1 text-sm backdrop-blur hover:text-sakura"
              >
                close ✕
              </button>
            </div>
            <div className="-mt-16 space-y-5 px-6 pb-10">
              <div className="relative flex gap-4">
                {hit.anime.cover_url && (
                  // eslint-disable-next-line @next/next/no-img-element
                  <img
                    src={hit.anime.cover_url}
                    alt=""
                    className="h-36 w-24 shrink-0 rounded-lg border border-white/10 object-cover shadow-xl"
                  />
                )}
                <div className="self-end">
                  {a?.title_native && <p className="font-jp text-sm text-sakura">{a.title_native}</p>}
                  <h2 className="text-2xl font-bold leading-tight">{hit.anime.title}</h2>
                  <p className="mt-1 text-sm text-moon/60">
                    {[hit.anime.format?.replace("_", " "), hit.anime.season_year, a?.studios?.[0]].filter(Boolean).join(" · ")}
                    {a?.average_score != null && <span className="ml-2 text-sakura">★ {a.average_score}%</span>}
                  </p>
                  <button
                    onClick={() => onToggleLike(hit.anime)}
                    aria-pressed={liked}
                    className={`mt-2 rounded-full border px-3 py-1 text-xs transition ${
                      liked ? "border-sakura bg-sakura/15 text-sakura" : "border-white/15 text-moon/70 hover:border-sakura/50 hover:text-sakura"
                    }`}
                  >
                    {liked ? "♥ liked" : "♡ like"}
                  </button>
                </div>
              </div>

              <div className="flex flex-wrap gap-1.5">
                {hit.anime.genres.map((g) => (
                  <span key={g} className="rounded-full bg-dusk/20 px-2.5 py-0.5 text-xs text-dusk">
                    {g}
                  </span>
                ))}
                {a?.tags?.slice(0, 8).map((t) => (
                  <span key={t} className="rounded-full border border-white/10 px-2.5 py-0.5 text-xs text-moon/60">
                    {t}
                  </span>
                ))}
              </div>

              {error && <p className="text-sm text-sakura-deep">{error}</p>}
              {!detail && !error && <div className="h-24 animate-pulse rounded-lg bg-white/5" />}
              {a?.synopsis && <p className="line-clamp-[8] whitespace-pre-line text-sm leading-relaxed text-moon/80">{a.synopsis}</p>}

              {cast.length > 0 && (
                <section>
                  <h3 className="mb-2 text-xs uppercase tracking-widest text-moon/50">Characters</h3>
                  <div className="scrollbar-none -mx-6 flex gap-3 overflow-x-auto px-6 pb-1">
                    {cast.map((c, i) => (
                      <motion.figure
                        key={c.id}
                        initial={{ opacity: 0, y: 16, rotate: -4 }}
                        animate={{ opacity: 1, y: 0, rotate: 0 }}
                        transition={{ delay: 0.05 * i, type: "spring", stiffness: 260, damping: 18 }}
                        whileHover={{ y: -4, rotate: i % 2 ? 2 : -2 }}
                        className="w-20 shrink-0"
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img src={c.image} alt="" loading="lazy" className="aspect-[3/4] w-full rounded-lg border border-white/10 object-cover object-top" />
                        <figcaption className="mt-1 text-[11px] leading-tight">
                          <span className="line-clamp-2 text-moon/80">{c.name}</span>
                          {c.role && <span className="text-moon/40">{c.role === "MAIN" ? "main" : c.role.toLowerCase()}</span>}
                        </figcaption>
                      </motion.figure>
                    ))}
                  </div>
                </section>
              )}

              {detail && detail.scenes.length > 0 && (
                <section>
                  <h3 className="mb-2 text-xs uppercase tracking-widest text-moon/50">Indexed scenes</h3>
                  <div className="scrollbar-none -mx-6 flex gap-3 overflow-x-auto px-6">
                    {detail.scenes.map((s) => {
                      const link = sceneLink(s);
                      return (
                        <figure key={s.scene_id} className="w-44 shrink-0">
                          <button
                            onClick={() => onSimilar(s.scene_id, `${hit.anime.title} · ${KIND_LABEL[s.kind] ?? s.kind}`)}
                            className="group relative block aspect-video w-full overflow-hidden rounded-lg border border-white/10"
                            title="Find similar scenes"
                          >
                            {/* eslint-disable-next-line @next/next/no-img-element */}
                            <img src={imageUrl(s.image_url)} alt="" loading="lazy" className="h-full w-full object-cover transition group-hover:scale-105" />
                            <span className="absolute inset-0 grid place-items-center bg-ink/60 text-xs opacity-0 transition group-hover:opacity-100">
                              more like this
                            </span>
                          </button>
                          <figcaption className="mt-1 flex justify-between text-[11px] text-moon/50">
                            <span>
                              {KIND_LABEL[s.kind] ?? s.kind}
                              {s.position != null && ` · ~${Math.round(s.position * 100)}%`}
                            </span>
                            {link && (
                              <a href={link} target="_blank" rel="noreferrer" className="hover:text-sakura">
                                watch ↗
                              </a>
                            )}
                          </figcaption>
                        </figure>
                      );
                    })}
                  </div>
                </section>
              )}

              {fans && fans.count > 0 && (
                <PosterRow
                  title={fans.model === "content" ? "Similar art & story" : "Fans also liked"}
                  subtitle={fans.model === "content" ? "no ratings yet: matched by poster and synopsis" : "from 100k MyAnimeList lists"}
                  items={fans.results.map((r) => r.anime)}
                  onOpen={(anime, position) => {
                    track({ type: "click", surface: "drawer", anime_id: anime.anime_id, position });
                    onOpenAnime(anime);
                  }}
                  isLiked={isLiked}
                  compact
                />
              )}

              {hit.anime.site_url && (
                <a
                  href={hit.anime.site_url}
                  target="_blank"
                  rel="noreferrer"
                  className="inline-block rounded-lg border border-white/10 px-4 py-2 text-sm text-moon/80 transition hover:border-sakura/50 hover:text-sakura"
                >
                  Open on AniList ↗
                </a>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
