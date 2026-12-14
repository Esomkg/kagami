// Writes src/data/featured-characters.json: the lead characters of AniList's most popular shows, one franchise each,
// for the landing-page parade. Re-run to refresh: `node scripts/featured-characters.mjs`.
import { writeFileSync } from "node:fs";

const SHOWS = 16;
const PER_SHOW = 2;
const query = `query {
  Page(perPage: 50) {
    media(type: ANIME, isAdult: false, sort: POPULARITY_DESC, format_in: [TV, MOVIE]) {
      id
      title { english romaji }
      characters(sort: [ROLE, FAVOURITES_DESC], perPage: ${PER_SHOW}) { nodes { id name { full } image { large } } }
    }
  }
}`;

const res = await fetch("https://graphql.anilist.co", {
  method: "POST",
  headers: { "Content-Type": "application/json", Accept: "application/json" },
  body: JSON.stringify({ query }),
});
if (!res.ok) throw new Error(`AniList ${res.status}`);
const media = (await res.json()).data.Page.media;

const franchise = (t) =>
  t
    .toLowerCase()
    .split(/[:(]| season| part| \d/)[0]
    .trim();
const seen = new Set();
const related = (f) =>
  [...seen].some((s) => f.startsWith(s) || s.startsWith(f)); // "attack on titan final" vs "attack on titan"
const out = [];
for (const m of media) {
  const title = m.title.english ?? m.title.romaji;
  if (related(franchise(title))) continue;
  const chars = m.characters.nodes.filter(
    (c) => c.image.large && !c.image.large.includes("/default."),
  );
  if (chars.length < PER_SHOW) continue;
  seen.add(franchise(title));
  for (const c of chars)
    out.push({
      id: c.id,
      name: c.name.full,
      image: c.image.large,
      anime_id: m.id,
      show: title,
    });
  if (seen.size === SHOWS) break;
}
writeFileSync(
  new URL("../src/data/featured-characters.json", import.meta.url),
  JSON.stringify(out, null, 2) + "\n",
);
console.log(`${out.length} characters from ${seen.size} shows`);
