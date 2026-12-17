// A binary heap of (id, distance) pairs in typed arrays, with no per-item
// allocation. "min" pops the closest first; "max" pops the farthest first.

export class Heap {
  private ids: Int32Array;
  private dists: Float64Array;
  size = 0;

  constructor(private readonly kind: "min" | "max", capacity = 64) {
    this.ids = new Int32Array(capacity);
    this.dists = new Float64Array(capacity);
  }

  private before(i: number, j: number): boolean {
    return this.kind === "min" ? this.dists[i] < this.dists[j] : this.dists[i] > this.dists[j];
  }

  private swap(i: number, j: number): void {
    const id = this.ids[i];
    this.ids[i] = this.ids[j];
    this.ids[j] = id;
    const d = this.dists[i];
    this.dists[i] = this.dists[j];
    this.dists[j] = d;
  }

  push(id: number, dist: number): void {
    if (this.size === this.ids.length) {
      const ids = new Int32Array(this.size * 2);
      ids.set(this.ids);
      this.ids = ids;
      const dists = new Float64Array(this.size * 2);
      dists.set(this.dists);
      this.dists = dists;
    }
    let i = this.size++;
    this.ids[i] = id;
    this.dists[i] = dist;
    while (i > 0) {
      const parent = (i - 1) >> 1;
      if (!this.before(i, parent)) break;
      this.swap(i, parent);
      i = parent;
    }
  }

  peekId(): number {
    return this.ids[0];
  }

  peekDist(): number {
    return this.dists[0];
  }

  pop(): number {
    const top = this.ids[0];
    this.size--;
    if (this.size > 0) {
      this.ids[0] = this.ids[this.size];
      this.dists[0] = this.dists[this.size];
      let i = 0;
      for (;;) {
        const l = 2 * i + 1, r = l + 1;
        let best = i;
        if (l < this.size && this.before(l, best)) best = l;
        if (r < this.size && this.before(r, best)) best = r;
        if (best === i) break;
        this.swap(i, best);
        i = best;
      }
    }
    return top;
  }

  clear(): void {
    this.size = 0;
  }

  // Everything in the heap, closest first.
  sorted(): { id: number; dist: number }[] {
    const out = Array.from({ length: this.size }, (_, i) => ({ id: this.ids[i], dist: this.dists[i] }));
    return out.sort((a, b) => a.dist - b.dist);
  }
}
