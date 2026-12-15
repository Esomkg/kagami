import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  clearCharacterCache,
  getCharacters,
  parseCharacters,
} from "./characters";

const reply = (ids: number[]) => ({
  data: {
    Page: {
      media: ids.map((id) => ({
        id,
        characters: {
          edges: [
            {
              role: "MAIN",
              node: {
                id: id * 10,
                name: { full: `Lead ${id}` },
                image: { large: `https://s4.anilist.co/c/${id}.png` },
              },
            },
            {
              role: "SUPPORTING",
              node: {
                id: id * 10 + 1,
                name: { full: "Nobody" },
                image: { large: "https://s4.anilist.co/c/default.jpg" },
              },
            },
          ],
        },
      })),
    },
  },
});

describe("parseCharacters", () => {
  it("keeps characters with real art and their role", () => {
    const got = parseCharacters(reply([1535]));
    expect(got.get(1535)).toEqual([
      {
        id: 15350,
        name: "Lead 1535",
        image: "https://s4.anilist.co/c/1535.png",
        role: "MAIN",
      },
    ]);
  });

  it("tolerates errors and empty replies", () => {
    expect(parseCharacters({}).size).toBe(0);
  });
});

describe("getCharacters", () => {
  beforeEach(() => clearCharacterCache());

  it("batches ids into one AniList request and caches the result", async () => {
    const fetcher = vi.fn(
      async (_url: string | URL | Request, init?: RequestInit) => {
        const { variables } = JSON.parse(String(init?.body));
        return new Response(JSON.stringify(reply(variables.ids)));
      },
    );
    const first = await getCharacters([1, 2], fetcher as typeof fetch);
    expect(first.get(1)?.[0].name).toBe("Lead 1");
    expect(fetcher).toHaveBeenCalledTimes(1);
    expect(
      JSON.parse(String(fetcher.mock.calls[0][1]?.body)).variables.ids,
    ).toEqual([1, 2]);

    const again = await getCharacters([2, 3], fetcher as typeof fetch);
    expect(fetcher).toHaveBeenCalledTimes(2);
    expect(
      JSON.parse(String(fetcher.mock.calls[1][1]?.body)).variables.ids,
    ).toEqual([3]);
    expect(again.get(2)?.[0].name).toBe("Lead 2");
  });

  it("returns no characters when AniList fails, and retries later", async () => {
    const down = vi.fn(async () => new Response("slow down", { status: 429 }));
    expect((await getCharacters([7], down as typeof fetch)).get(7)).toEqual([]);
    const up = vi.fn(async () => new Response(JSON.stringify(reply([7]))));
    expect((await getCharacters([7], up as typeof fetch)).get(7)?.length).toBe(
      1,
    );
  });
});
