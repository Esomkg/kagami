"use client";

import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useEffect, useRef, useState, useSyncExternalStore } from "react";
import { FEATURED, SFX } from "@/lib/showcase";

const INTERVAL = 6000;
const n = FEATURED.length;
const noop = () => () => {};

/** Manga-page hero: one featured character per panel, slash-wiping to the next every few seconds. */
export function MangaShowcase({ onPick }: { onPick: (animeId: number) => void }) {
  const [i, setI] = useState(0);
  const [paused, setPaused] = useState(false);
  const [hovered, setHovered] = useState(false);
  const [focused, setFocused] = useState(false);
  // false during SSR and hydration, so the static HTML always matches the first client render
  const hydrated = useSyncExternalStore(noop, () => true, () => false);
  const reduce = useReducedMotion() && hydrated;
  const main = useRef<HTMLButtonElement>(null);
  const left = useRef(INTERVAL);
  const running = !paused && !hovered && !focused && !reduce;

  useEffect(() => {
    left.current = INTERVAL;
  }, [i]);

  // resumes with the time left on the slide, in step with the paused CSS progress bar
  useEffect(() => {
    if (!running) return;
    const start = Date.now();
    const t = setTimeout(() => setI((k) => (k + 1) % n), left.current);
    return () => {
      clearTimeout(t);
      left.current -= Date.now() - start;
    };
  }, [i, running]);

  const c = FEATURED[i];
  const upcoming = [1, 2, 3].map((k) => (i + k) % n);

  return (
    <section
      aria-roledescription="carousel"
      aria-label="Featured characters"
      className="relative mx-auto mt-14 w-full max-w-5xl"
      onPointerEnter={() => setHovered(true)}
      onPointerLeave={() => setHovered(false)}
      onFocus={(e) => setFocused(!(e.target as HTMLElement).closest("[data-autoplay-toggle]"))}
      onBlur={(e) => !e.currentTarget.contains(e.relatedTarget) && setFocused(false)}
    >
      <div className="grid gap-3 sm:grid-cols-[1fr_210px]">
        <button
          ref={main}
          onClick={() => onPick(c.anime_id)}
          aria-label={`${c.name} from ${c.show}: open the show`}
          className="manga-panel group relative h-72 overflow-hidden text-left sm:h-[400px]"
        >
          <AnimatePresence initial={false}>
            <motion.div
              key={c.id}
              className="absolute inset-0 z-20"
              initial={reduce ? { opacity: 0 } : { clipPath: "polygon(0% 0%, 0% 0%, -40% 100%, -40% 100%)" }}
              animate={reduce ? { opacity: 1 } : { clipPath: "polygon(0% 0%, 140% 0%, 100% 100%, -40% 100%)" }}
              exit={{ zIndex: 10, scale: 1.06, filter: "brightness(0.45)" }}
              transition={{ duration: reduce ? 0.2 : 0.75, ease: [0.75, 0, 0.2, 1] }}
            >
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img src={c.banner ?? c.image} alt="" className="absolute inset-0 h-full w-full object-cover opacity-50 grayscale contrast-125" />
              <div className="halftone absolute inset-0" />
              <div className="absolute inset-0 bg-gradient-to-r from-ink via-ink/70 to-dusk/30" />
              <div className="speedlines absolute inset-0" />

              <motion.span
                className="absolute left-4 top-4 bg-moon px-2 py-0.5 font-jp text-xs font-black tracking-widest text-ink sm:text-sm"
                initial={{ x: -30, opacity: 0 }}
                animate={{ x: 0, opacity: 1 }}
                transition={{ delay: 0.45 }}
              >
                {c.show_native ?? c.show}
              </motion.span>

              {c.native && (
                <motion.p
                  lang="ja"
                  className="manga-vertical absolute left-5 top-14 max-h-[50%] font-jp text-4xl font-black leading-none text-moon sm:left-8 sm:top-16 sm:max-h-[56%] sm:text-[44px]"
                  initial={{ y: -40, opacity: 0 }}
                  animate={{ y: 0, opacity: 1 }}
                  transition={{ delay: 0.35, type: "spring", stiffness: 180, damping: 16 }}
                >
                  {/* one column per name part, like a manga name card */}
                  {c.native.split(/[・=＝\s]+/).map((part, k) => (
                    <span key={k} className="block">
                      {part}
                    </span>
                  ))}
                </motion.p>
              )}

              <motion.div
                className="absolute bottom-4 right-4 aspect-[2/3] h-[80%] sm:right-12 sm:h-[86%]"
                initial={{ x: 80, scale: 1.15, rotate: 6, opacity: 0 }}
                animate={{ x: 0, scale: 1, rotate: 2, opacity: 1 }}
                transition={{ delay: 0.2, type: "spring", stiffness: 140, damping: 14 }}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={c.image}
                  alt=""
                  className="h-full w-full border-[5px] border-moon object-cover object-top shadow-[10px_10px_0_0_var(--color-ink)] transition duration-500 group-hover:rotate-[-2deg] group-hover:scale-[1.03]"
                />
              </motion.div>

              <motion.span
                aria-hidden
                lang="ja"
                className="manga-sfx absolute right-[38%] top-6 font-jp text-4xl font-black text-sakura sm:right-[34%] sm:text-6xl"
                initial={{ scale: 0.3, rotate: -30, opacity: 0 }}
                animate={{ scale: 1, rotate: -12, opacity: 1 }}
                transition={{ delay: 0.55, type: "spring", stiffness: 320, damping: 12 }}
              >
                {SFX[i % SFX.length]}
              </motion.span>

              <motion.div
                className="absolute bottom-5 left-4 max-w-[55%] border-[3px] border-ink bg-moon px-3 py-2 text-ink shadow-[5px_5px_0_0_var(--color-sakura-deep)] sm:left-8"
                initial={{ y: 30, opacity: 0 }}
                animate={{ y: 0, opacity: 1 }}
                transition={{ delay: 0.5 }}
              >
                <p className="text-base font-black uppercase leading-tight tracking-tight sm:text-2xl">{c.name}</p>
                <p className="mt-0.5 text-[11px] font-semibold text-ink/70 sm:text-xs">
                  {c.show}
                  {c.role && <span className="text-sakura-deep"> · {c.role}</span>}
                </p>
              </motion.div>
            </motion.div>
          </AnimatePresence>
          {!reduce && (
            <motion.span
              key={`slash-${c.id}`}
              aria-hidden
              className="pointer-events-none absolute -top-1/4 z-30 h-[150%] w-6 rotate-[22deg] bg-moon shadow-[0_0_30px_10px_rgb(255_143_184/0.7)]"
              initial={{ left: "-10%", opacity: 1 }}
              animate={{ left: "115%", opacity: 0 }}
              transition={{ duration: 0.75, ease: [0.75, 0, 0.2, 1] }}
            />
          )}
        </button>

        <div className="grid grid-cols-3 gap-3 sm:grid-cols-1">
          {upcoming.map((k, j) => {
            const u = FEATURED[k];
            return (
              <button
                key={u.id}
                onClick={() => {
                  setI(k);
                  main.current?.focus(); // the clicked preview unmounts; keep keyboard focus on the new main panel
                }}
                aria-label={`Show ${u.name} from ${u.show}`}
                className={`manga-panel group relative h-28 overflow-hidden sm:h-auto ${j === 1 ? "sm:-rotate-1" : "sm:rotate-1"}`}
              >
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img src={u.image} alt="" className="absolute inset-0 h-full w-full object-cover object-top grayscale transition duration-300 group-hover:scale-105 group-hover:grayscale-0 group-focus-visible:grayscale-0" />
                <div className="halftone absolute inset-0 opacity-60 transition group-hover:opacity-0" />
                <span className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-ink to-transparent px-2 pb-1.5 pt-6 text-left text-[11px] font-bold leading-tight text-moon">
                  {u.name}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      <div className="mt-3 flex items-center gap-3 text-xs text-moon/50">
        {!reduce && (
          <button
            data-autoplay-toggle
            onClick={() => setPaused((p) => !p)}
            aria-label={paused ? "Play the character showcase" : "Pause the character showcase"}
            className="grid h-7 w-7 place-items-center rounded-full border border-white/15 text-moon/70 transition hover:border-sakura hover:text-sakura"
          >
            {paused ? "▶" : "❚❚"}
          </button>
        )}
        <div className="h-[3px] flex-1 overflow-hidden rounded-full bg-white/10">
          {!reduce && (
            <div
              key={i}
              className="manga-progress h-full bg-gradient-to-r from-sakura to-dusk"
              style={{ animationDuration: `${INTERVAL}ms`, animationPlayState: running ? "running" : "paused" }}
            />
          )}
        </div>
        <span className="font-mono tabular-nums">
          {String(i + 1).padStart(2, "0")} / {n}
        </span>
      </div>
    </section>
  );
}
