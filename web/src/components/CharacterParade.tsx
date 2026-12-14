"use client";

import featured from "@/data/featured-characters.json";

export type FeaturedCharacter = {
  id: number;
  name: string;
  image: string;
  anime_id: number;
  show: string;
};

/** Two rows of lead characters from popular shows drifting in opposite directions; click one to open its show. */
export function CharacterParade({
  onPick,
}: {
  onPick: (animeId: number) => void;
}) {
  const chars = featured as FeaturedCharacter[];
  const half = Math.ceil(chars.length / 2);
  const rows = [chars.slice(0, half), chars.slice(half)];
  return (
    <section
      aria-label="Characters in the mirror"
      className="parade relative mx-auto mt-12 w-full max-w-5xl space-y-3"
    >
      {rows.map((row, r) => (
        <div key={r} className="overflow-hidden pb-6 pt-2">
          {/* doubled so the -50% loop is seamless */}
          <div
            className={`parade-track flex w-max gap-4 ${r ? "parade-reverse" : ""}`}
          >
            {[...row, ...row].map((c, i) => (
              <button
                key={`${c.id}-${i}`}
                onClick={() => onPick(c.anime_id)}
                onFocus={(e) => {
                  // focus can land before the row stops drifting; reveal it once it is parked
                  const el = e.currentTarget;
                  requestAnimationFrame(() => el.scrollIntoView({ block: "nearest", inline: "nearest" }));
                }}
                aria-hidden={i >= row.length}
                tabIndex={i >= row.length ? -1 : 0}
                title={`${c.name} · ${c.show}`}
                className="group relative shrink-0"
              >
                <span
                  className="bob block"
                  style={{ animationDelay: `${(i % row.length) * -0.37}s` }}
                >
                  <span className="block rounded-full bg-linear-135 from-sakura via-dusk to-sakura-deep p-[2px] transition duration-300 group-hover:scale-110 group-focus-visible:scale-110">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={c.image}
                      alt={c.name}
                      loading="lazy"
                      className="h-16 w-16 rounded-full border-2 border-ink object-cover object-top sm:h-20 sm:w-20"
                    />
                  </span>
                </span>
                <span className="pointer-events-none absolute left-1/2 top-full z-10 mt-1 -translate-x-1/2 whitespace-nowrap rounded-full bg-ink-3/95 px-2 py-0.5 text-[11px] text-moon/90 opacity-0 transition group-hover:opacity-100 group-focus-visible:opacity-100">
                  {c.name} <span className="text-sakura/80">· {c.show}</span>
                </span>
              </button>
            ))}
          </div>
        </div>
      ))}
    </section>
  );
}
