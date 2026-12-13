"use client";

import { motion } from "framer-motion";
import { type ReactNode, useEffect, useRef } from "react";
import type { AnimeSummary } from "@/lib/api";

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
  // new results start from their top pick, not wherever the previous row was scrolled to
  useEffect(() => {
    scroller.current?.scrollTo({ left: 0 });
  }, [ids]);

  if (!items.length) return null;
  return (
    <section>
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
