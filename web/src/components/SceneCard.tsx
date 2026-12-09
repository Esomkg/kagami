"use client";

import { motion } from "framer-motion";
import type { SceneHit } from "@/lib/api";
import { imageUrl, KIND_LABEL } from "@/lib/api";

type Props = { hit: SceneHit; index: number; topScore: number; onOpen: (hit: SceneHit) => void; onSimilar: (hit: SceneHit) => void };

export function SceneCard({ hit, index, topScore, onOpen, onSimilar }: Props) {
  const wide = hit.kind !== "cover";
  return (
    <motion.article
      layout
      initial={{ opacity: 0, y: 24, scale: 0.97 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      exit={{ opacity: 0, scale: 0.95 }}
      transition={{ delay: Math.min(index, 16) * 0.035, type: "spring", stiffness: 260, damping: 26 }}
      className={`sheen group relative overflow-hidden rounded-xl border border-white/10 bg-ink-3 ${
        wide ? "sm:col-span-2" : "row-span-2"
      }`}
      data-testid="scene-card"
    >
      <button onClick={() => onOpen(hit)} className="block h-full w-full text-left" aria-label={`Open ${hit.anime.title}`}>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img
          src={imageUrl(hit.image_url)}
          alt={`${hit.anime.title} (${KIND_LABEL[hit.kind] ?? hit.kind})`}
          loading="lazy"
          className="h-full w-full object-cover transition duration-500 group-hover:scale-105"
        />
        <div className="absolute inset-0 bg-gradient-to-t from-ink via-ink/20 to-transparent opacity-90" />
        <div className="absolute inset-x-0 bottom-0 p-3">
          <div className="mb-1.5 flex items-center gap-2 text-[11px] uppercase tracking-wider">
            <span className="rounded bg-sakura/20 px-1.5 py-0.5 text-sakura">{KIND_LABEL[hit.kind] ?? hit.kind}</span>
            {hit.anime.season_year && <span className="text-moon/50">{hit.anime.season_year}</span>}
            {hit.anime.format && <span className="text-moon/50">{hit.anime.format.replace("_", " ")}</span>}
          </div>
          <h3 className="line-clamp-2 font-semibold leading-snug">{hit.anime.title}</h3>
          <div className="mt-2 h-1 overflow-hidden rounded-full bg-white/10" title={`similarity ${hit.score.toFixed(3)} (bar is relative to the best match)`}>
            <div
              className="h-full rounded-full bg-gradient-to-r from-sakura-deep to-dusk"
              style={{ width: `${Math.max(4, Math.min(100, (hit.score / (topScore || 1)) * 100))}%` }}
            />
          </div>
        </div>
      </button>
      <button
        onClick={() => onSimilar(hit)}
        className="absolute right-2 top-2 rounded-full bg-ink/70 px-2.5 py-1 text-xs text-moon/80 opacity-0 backdrop-blur transition group-hover:opacity-100 focus:opacity-100 hover:text-sakura"
      >
        more like this
      </button>
    </motion.article>
  );
}
