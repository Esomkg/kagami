import { API_BASE } from "./api";

/** What the visitor did; the API adds the time, the visitor's A/B arm, and stores it for retraining and analysis. */
export type TrackedEvent = {
  type: "search" | "click" | "like" | "unlike";
  surface?: "search" | "for_you" | "drawer";
  anime_id?: number;
  position?: number;
  query?: string;
  mode?: "text" | "image" | "similar";
  results?: number;
  request_id?: string;
};

const VISITOR_KEY = "kagami.visitor";
const VALID = /^[A-Za-z0-9_-]{8,64}$/;

/** An anonymous id kept in localStorage: it picks the visitor's A/B arm and keys their online features. */
export function visitorId(storage: Pick<Storage, "getItem" | "setItem"> = localStorage): string {
  let id = storage.getItem(VISITOR_KEY);
  if (!id || !VALID.test(id)) {
    id = crypto.randomUUID();
    storage.setItem(VISITOR_KEY, id);
  }
  return id;
}

/** Batches events: searches wait up to `delayMs`; clicks and likes go at once so the next recommendation sees them. */
export class EventQueue {
  private queue: TrackedEvent[] = [];
  private timer: ReturnType<typeof setTimeout> | null = null;

  constructor(
    private send: (events: TrackedEvent[]) => void,
    private delayMs = 2000,
    private maxBatch = 50,
  ) {}

  push(event: TrackedEvent) {
    this.queue.push(event);
    if (event.type !== "search" || this.queue.length >= this.maxBatch) this.flush();
    else if (!this.timer) this.timer = setTimeout(() => this.flush(), this.delayMs);
  }

  flush() {
    if (this.timer) clearTimeout(this.timer);
    this.timer = null;
    while (this.queue.length) this.send(this.queue.splice(0, this.maxBatch));
  }
}

let queue: EventQueue | null = null;

function defaultQueue(): EventQueue {
  if (!queue) {
    const q = new EventQueue((events) => {
      // keepalive lets the last batch finish while the page unloads; events are best-effort
      fetch(`${API_BASE}/events`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ visitor_id: visitorId(), events }),
        keepalive: true,
      }).catch(() => {});
    });
    window.addEventListener("pagehide", () => q.flush());
    queue = q;
  }
  return queue;
}

export function track(event: TrackedEvent) {
  if (typeof window === "undefined") return;
  defaultQueue().push(event);
}
