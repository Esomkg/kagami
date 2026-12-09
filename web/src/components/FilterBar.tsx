"use client";

import type { Facets, Filters } from "@/lib/api";
import { KIND_LABEL } from "@/lib/api";

type Props = { facets: Facets | null; filters: Filters; onChange: (f: Filters) => void };

const select =
  "rounded-lg border border-white/10 bg-ink-2 px-3 py-1.5 text-sm text-moon/80 outline-none focus:border-sakura/60";

export function FilterBar({ facets, filters, onChange }: Props) {
  const set = (patch: Partial<Filters>) => onChange({ ...filters, ...patch });
  const years =
    facets?.year_min != null && facets.year_max != null
      ? Array.from({ length: facets.year_max - facets.year_min + 1 }, (_, i) => facets.year_max! - i)
      : [];
  const active = Object.values(filters).some((v) => v !== undefined && v !== "");

  return (
    <div className="flex flex-wrap items-center gap-2 text-sm">
      <select aria-label="Genre" className={select} value={filters.genre ?? ""} onChange={(e) => set({ genre: e.target.value || undefined })}>
        <option value="">All genres</option>
        {facets?.genres.map((g) => (
          <option key={g.value} value={g.value}>
            {g.value} ({g.count})
          </option>
        ))}
      </select>
      <select aria-label="Format" className={select} value={filters.format ?? ""} onChange={(e) => set({ format: e.target.value || undefined })}>
        <option value="">Any format</option>
        {facets?.formats.map((f) => (
          <option key={f} value={f}>
            {f.replace("_", " ")}
          </option>
        ))}
      </select>
      <select
        aria-label="From year"
        className={select}
        value={filters.year_min ?? ""}
        onChange={(e) => set({ year_min: e.target.value ? Number(e.target.value) : undefined })}
      >
        <option value="">From</option>
        {years.map((y) => (
          <option key={y}>{y}</option>
        ))}
      </select>
      <select
        aria-label="To year"
        className={select}
        value={filters.year_max ?? ""}
        onChange={(e) => set({ year_max: e.target.value ? Number(e.target.value) : undefined })}
      >
        <option value="">To</option>
        {years.map((y) => (
          <option key={y}>{y}</option>
        ))}
      </select>
      <div className="flex overflow-hidden rounded-lg border border-white/10">
        {["", ...(facets?.kinds ?? [])].map((k) => (
          <button
            key={k || "all"}
            onClick={() => set({ kind: k || undefined })}
            className={`px-3 py-1.5 transition ${
              (filters.kind ?? "") === k ? "bg-sakura/20 text-sakura" : "text-moon/60 hover:bg-white/5"
            }`}
          >
            {k ? KIND_LABEL[k] ?? k : "all scenes"}
          </button>
        ))}
      </div>
      <label className="flex items-center gap-2 text-moon/60">
        <input
          type="checkbox"
          checked={filters.per_anime === 0}
          onChange={(e) => set({ per_anime: e.target.checked ? 0 : undefined })}
          className="accent-sakura"
        />
        every scene per show
      </label>
      {active && (
        <button onClick={() => onChange({})} className="text-moon/50 underline-offset-4 hover:text-sakura hover:underline">
          clear
        </button>
      )}
    </div>
  );
}
