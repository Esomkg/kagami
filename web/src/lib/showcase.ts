import featured from "../data/featured-characters.json";

export type FeaturedCharacter = {
  id: number;
  name: string;
  native: string | null;
  role: string | null;
  image: string;
  anime_id: number;
  show: string;
  show_native: string | null;
  banner: string | null;
};

/** Round-robin over shows so neighbouring panels never come from the same show. */
export function showcaseOrder(chars: FeaturedCharacter[]): FeaturedCharacter[] {
  const byShow = new Map<number, FeaturedCharacter[]>();
  for (const c of chars) byShow.set(c.anime_id, [...(byShow.get(c.anime_id) ?? []), c]);
  const groups = [...byShow.values()];
  const out: FeaturedCharacter[] = [];
  for (let k = 0; out.length < chars.length; k++) for (const g of groups) if (g[k]) out.push(g[k]);
  return out;
}

export const FEATURED = showcaseOrder(featured as FeaturedCharacter[]);

/** Manga sound effects stamped next to the featured character. */
export const SFX = ["ドン!", "ゴゴゴ", "バーン!", "ドドド", "ズバッ!"];
