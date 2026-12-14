"use client";

import { motion } from "framer-motion";
import { type ReactNode, useEffect, useRef, useState } from "react";
import type { AnimeSummary } from "@/lib/api";
import { useCharacters } from "@/lib/characters";

type Props = {
  title: string;
  subtitle?: string;
  items: AnimeSummary[];
  onOpen: (anime: AnimeSummary, position: number) => void;
  isLiked?: (id: number) => boolean;
  compact?: boolean;
  /** rendered under each poster, e.g. "why this?" */
  footer?: (anime: AnimeSummary) => ReactNode;
};

/** A horizontally scrolling row of key-art posters. */
export function PosterRow({ title, subtitle, items, onOpen, isLiked, compact, footer }: Props) {
  const scroller = useRef<HTMLDivElement>(null);
  const ids = items.map((a) => a.anime_id).join(",");
  // characters load on the row's first hover/focus: one AniList request per row, only for rows people look at
  const [warm, setWarm] = useState(false);
  const chars = useCharacters(ids ? ids.split(",").map(Number) : [], warm);
  // new results start from their top pick, not wherever the previous row was scrolled to
  useEffect(() => {
    scroller.current?.scrollTo({ left: 0 });
  }, [ids]);

  if (!items.length) return null;
  return (
    <section onPointerEnter={() => setWarm(true)} onFocus={() => setWarm(true)}>
      <div className="mb-2 flex items-baseline justify-between gap-4">
        <h3 className="text-xs uppercase tracking-widest text-moon/50">{title}</h3>
        {subtitle && <p className="truncate text-xs text-moon/40">{subtitle}</p>}
      </div>
      <div ref={scroller} className="scrollbar-none -mx-6 flex gap-3 overflow-x-auto px-6 pb-1">
        {items.map((a, i) => (
          <motion.div
            key={a.anime_id}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: Math.min(i, 12) * 0.03 }}
            className={`shrink-0 ${compact ? "w-24" : "w-32"}`}
          >
            <button onClick={() => onOpen(a, i)} className="group w-full text-left" title={a.title}>
            <div className="relative aspect-[2/3] overflow-hidden rounded-lg border border-white/10 bg-white/5">
              {a.cover_url && (
                // eslint-disable-next-line @next/next/no-img-element
                <img src={a.cover_url} alt="" loading="lazy" className="h-full w-full object-cover transition group-hover:scale-105" />
              )}
              {!!chars.get(a.anime_id)?.length && (
                <span className="absolute inset-x-0 bottom-0 flex justify-center gap-1 bg-gradient-to-t from-ink/95 via-ink/60 to-transparent px-1 pb-1.5 pt-8 opacity-0 transition duration-300 group-hover:opacity-100 group-focus-visible:opacity-100">
                  {chars.get(a.anime_id)!.slice(0, 3).map((c, j) => (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      key={c.id}
                      src={c.image}
                      alt={c.name}
                      title={c.name}
                      style={{ transitionDelay: `${j * 70}ms` }}
                      className={`translate-y-5 rounded-full border-2 border-ink object-cover object-top opacity-0 shadow-lg transition duration-300 group-hover:translate-y-0 group-hover:opacity-100 group-focus-visible:translate-y-0 group-focus-visible:opacity-100 ${
                        compact ? "h-7 w-7" : "h-9 w-9"
                      }`}
                    />
                  ))}
                </span>
              )}
              {isLiked?.(a.anime_id) && (
                <span className="absolute right-1.5 top-1.5 rounded-full bg-ink/70 px-1.5 text-xs text-sakura">♥</span>
              )}
            </div>
            <p className="mt-1 line-clamp-2 text-xs leading-snug text-moon/80 group-hover:text-sakura">{a.title}</p>
            </button>
            {footer?.(a)}
          </motion.div>
        ))}
      </div>
    </section>
  );
}
