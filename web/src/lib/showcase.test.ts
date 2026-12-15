import { describe, expect, it } from "vitest";
import { FEATURED, type FeaturedCharacter, showcaseOrder } from "./showcase";

const c = (id: number, anime_id: number) => ({ id, anime_id }) as FeaturedCharacter;

describe("showcaseOrder", () => {
  it("alternates shows and keeps every character", () => {
    const order = showcaseOrder([c(1, 10), c(2, 10), c(3, 20), c(4, 20), c(5, 30)]);
    expect(order.map((x) => x.id)).toEqual([1, 3, 5, 2, 4]);
  });

  it("never puts two characters from one show next to each other in the shipped set", () => {
    expect(FEATURED.length).toBeGreaterThan(8);
    FEATURED.slice(1).forEach((x, i) => expect(x.anime_id).not.toBe(FEATURED[i].anime_id));
    for (const x of FEATURED) expect(x.native && x.banner).toBeTruthy();
  });
});
