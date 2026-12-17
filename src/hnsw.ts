// Hierarchical Navigable Small World graphs (Malkov & Yashunin, 2016): the
// approximate nearest-neighbour index behind most vector databases.
//
// Every vector is a node. Each node gets a random top level, with higher levels
// exponentially rarer, and links to its closest neighbours on every level up to
// its top. A search starts at the single entry point on the top level, walks
// greedily towards the query, drops a level, and repeats; on the bottom level
// it keeps a beam of the ef best candidates. The upper levels act like an
// express lane, so a search touches a few hundred nodes instead of all of them.

import { distanceFor, normalize, type Distance, type Metric } from "./distance";
import { Heap } from "./heap";

export interface HnswOptions {
  dim: number;
  metric?: Metric;
  // Links per node on the upper levels; twice this on the bottom level.
  M?: number;
  // Beam width while building. Higher builds slower and finds better neighbours.
  efConstruction?: number;
  seed?: number;
}

export interface Hit {
  index: number;
  distance: number;
}

export interface SearchOptions {
  // Beam width while searching: the main speed/recall dial.
  ef?: number;
  // Only nodes for which this returns true are returned. The search still walks through the rest.
  filter?: (index: number) => boolean;
}

export class Hnsw {
  readonly dim: number;
  readonly metric: Metric;
  readonly M: number;
  readonly efConstruction: number;
  private readonly maxLinks0: number;
  private readonly levelScale: number;
  private readonly distance: Distance;
  private vectors: Float32Array;
  private levels: number[] = [];
  // links[node][level] = neighbour indexes.
  private links: number[][][] = [];
  private deleted: Uint8Array;
  private entry = -1;
  private maxLevel = -1;
  private live = 0;
  private visited: Uint32Array;
  private stamp = 0;
  private rngState: number;

  constructor(options: HnswOptions) {
    if (!Number.isInteger(options.dim) || options.dim < 1) throw new RangeError("dim must be a positive whole number");
    this.dim = options.dim;
    this.metric = options.metric ?? "cosine";
    this.M = options.M ?? 16;
    this.efConstruction = options.efConstruction ?? 200;
    if (this.M < 2) throw new RangeError("M must be at least 2");
    this.maxLinks0 = this.M * 2;
    this.levelScale = 1 / Math.log(this.M);
    this.distance = distanceFor(this.metric, this.dim);
    this.vectors = new Float32Array(this.dim * 64);
    this.deleted = new Uint8Array(64);
    this.visited = new Uint32Array(64);
    this.rngState = (options.seed ?? 42) >>> 0 || 1;
  }

  // Nodes ever added, including deleted ones.
  get length(): number {
    return this.levels.length;
  }

  // Nodes that can still be returned.
  get size(): number {
    return this.live;
  }

  isDeleted(index: number): boolean {
    return this.deleted[index] === 1;
  }

  vector(index: number): Float32Array {
    return this.vectors.slice(index * this.dim, (index + 1) * this.dim);
  }

  private random(): number {
    let t = (this.rngState = (this.rngState + 0x6d2b79f5) >>> 0);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  private prepare(vector: ArrayLike<number>): Float32Array {
    if (vector.length !== this.dim) throw new RangeError(`expected ${this.dim} dimensions, got ${vector.length}`);
    const copy = Float32Array.from(vector);
    for (const v of copy) if (!Number.isFinite(v)) throw new RangeError("vector values must be finite numbers");
    return this.metric === "cosine" ? normalize(copy) : copy;
  }

  private grow(): void {
    const capacity = this.deleted.length * 2;
    const vectors = new Float32Array(capacity * this.dim);
    vectors.set(this.vectors);
    this.vectors = vectors;
    const deleted = new Uint8Array(capacity);
    deleted.set(this.deleted);
    this.deleted = deleted;
    this.visited = new Uint32Array(capacity);
    this.stamp = 0;
  }

  private dist(a: number, b: number): number {
    return this.distance(this.vectors, a * this.dim, this.vectors, b * this.dim);
  }

  // A fresh "visited" set in O(1): bump the stamp instead of clearing an array.
  private nextStamp(): number {
    if (++this.stamp === 0xffffffff) {
      this.visited.fill(0);
      this.stamp = 1;
    }
    return this.stamp;
  }

  // The beam search on one level. Returns up to ef nodes, as a max-heap so the
  // farthest of the current best is always on top and cheap to evict.
  private searchLevel(query: Float32Array, entries: readonly number[], ef: number, level: number): Heap {
    const stamp = this.nextStamp();
    const candidates = new Heap("min", ef * 2);
    const best = new Heap("max", ef + 1);
    for (const e of entries) {
      this.visited[e] = stamp;
      const d = this.distance(query, 0, this.vectors, e * this.dim);
      candidates.push(e, d);
      best.push(e, d);
    }
    while (candidates.size > 0) {
      const closest = candidates.peekDist();
      if (best.size >= ef && closest > best.peekDist()) break;
      const node = candidates.pop();
      for (const next of this.links[node][level] ?? []) {
        if (this.visited[next] === stamp) continue;
        this.visited[next] = stamp;
        const d = this.distance(query, 0, this.vectors, next * this.dim);
        if (best.size < ef || d < best.peekDist()) {
          candidates.push(next, d);
          best.push(next, d);
          if (best.size > ef) best.pop();
        }
      }
    }
    return best;
  }

  // The paper's neighbour-selection heuristic: take candidates closest first, but
  // skip one if it is closer to an already chosen neighbour than to the new node.
  // That spreads links out in different directions, which keeps the graph
  // navigable across clusters. Skipped candidates top the list up if room is left.
  private selectNeighbours(candidates: { id: number; dist: number }[], max: number): number[] {
    const chosen: { id: number; dist: number }[] = [];
    const skipped: number[] = [];
    for (const c of candidates) {
      if (chosen.length >= max) break;
      if (chosen.every((r) => this.dist(c.id, r.id) >= c.dist)) chosen.push(c);
      else skipped.push(c.id);
    }
    const out = chosen.map((c) => c.id);
    for (const id of skipped) {
      if (out.length >= max) break;
      out.push(id);
    }
    return out;
  }

  add(vector: ArrayLike<number>): number {
    const prepared = this.prepare(vector);
    const index = this.levels.length;
    if (index === this.deleted.length) this.grow();
    this.vectors.set(prepared, index * this.dim);
    const level = Math.floor(-Math.log(1 - this.random()) * this.levelScale);
    this.levels.push(level);
    this.links.push(Array.from({ length: level + 1 }, () => []));
    this.live++;

    if (this.entry === -1) {
      this.entry = index;
      this.maxLevel = level;
      return index;
    }

    // Greedy descent through the levels above this node's top.
    let current = this.entry;
    let currentDist = this.dist(index, current);
    for (let l = this.maxLevel; l > level; l--) {
      for (let improved = true; improved; ) {
        improved = false;
        for (const next of this.links[current][l]) {
          const d = this.dist(index, next);
          if (d < currentDist) {
            current = next;
            currentDist = d;
            improved = true;
          }
        }
      }
    }

    // On each of this node's levels, find neighbours and link both ways.
    let entries = [current];
    for (let l = Math.min(level, this.maxLevel); l >= 0; l--) {
      const found = this.searchLevel(prepared, entries, this.efConstruction, l).sorted();
      const max = l === 0 ? this.maxLinks0 : this.M;
      const neighbours = this.selectNeighbours(found, this.M);
      this.links[index][l] = neighbours;
      for (const n of neighbours) {
        const theirs = this.links[n][l];
        theirs.push(index);
        if (theirs.length > max) {
          const ranked = theirs.map((id) => ({ id, dist: this.dist(n, id) })).sort((a, b) => a.dist - b.dist);
          this.links[n][l] = this.selectNeighbours(ranked, max);
        }
      }
      entries = found.map((f) => f.id);
    }

    if (level > this.maxLevel) {
      this.entry = index;
      this.maxLevel = level;
    }
    return index;
  }

  // Deleted nodes stay in the graph as stepping stones, so the links around them
  // still work; they are just never returned. Collection.compact() rebuilds
  // without them once they pile up.
  remove(index: number): boolean {
    if (index < 0 || index >= this.levels.length || this.deleted[index]) return false;
    this.deleted[index] = 1;
    this.live--;
    return true;
  }

  search(query: ArrayLike<number>, k: number, options: SearchOptions = {}): Hit[] {
    if (!Number.isInteger(k) || k < 1) throw new RangeError("k must be a positive whole number");
    if (this.live === 0) return [];
    const q = this.prepare(query);
    const keep = (i: number) => !this.deleted[i] && (!options.filter || options.filter(i));

    let current = this.entry;
    let currentDist = this.distance(q, 0, this.vectors, current * this.dim);
    for (let l = this.maxLevel; l > 0; l--) {
      for (let improved = true; improved; ) {
        improved = false;
        for (const next of this.links[current][l]) {
          const d = this.distance(q, 0, this.vectors, next * this.dim);
          if (d < currentDist) {
            current = next;
            currentDist = d;
            improved = true;
          }
        }
      }
    }

    // A filter or deletions can hide most of what the beam finds. Widen the beam
    // until k pass, and if the filter is so selective that even that fails, scan.
    for (let ef = Math.max(options.ef ?? 64, k); ; ef *= 2) {
      const hits = this.searchLevel(q, [current], ef, 0)
        .sorted()
        .filter((h) => keep(h.id))
        .slice(0, k);
      if (hits.length >= k || hits.length >= this.live) return hits.map((h) => ({ index: h.id, distance: h.dist }));
      if (ef >= this.levels.length) return this.scanPrepared(q, k, keep);
    }
  }

  // Exact search by checking everything. The ground truth for measuring recall.
  scan(query: ArrayLike<number>, k: number, filter?: (index: number) => boolean): Hit[] {
    return this.scanPrepared(this.prepare(query), k, (i) => !this.deleted[i] && (!filter || filter(i)));
  }

  private scanPrepared(q: Float32Array, k: number, keep: (index: number) => boolean): Hit[] {
    const heap = new Heap("max", k + 1);
    for (let i = 0; i < this.levels.length; i++) {
      if (!keep(i)) continue;
      const d = this.distance(q, 0, this.vectors, i * this.dim);
      if (heap.size < k || d < heap.peekDist()) {
        heap.push(i, d);
        if (heap.size > k) heap.pop();
      }
    }
    return heap.sorted().map((h) => ({ index: h.id, distance: h.dist }));
  }

  // Basic health numbers about the graph.
  stats(): { nodes: number; live: number; levels: number; averageDegree: number } {
    let links = 0;
    for (const node of this.links) links += node[0]?.length ?? 0;
    return {
      nodes: this.levels.length,
      live: this.live,
      levels: this.maxLevel + 1,
      averageDegree: this.levels.length === 0 ? 0 : links / this.levels.length,
    };
  }

  // A compact snapshot: vectors, levels, links and tombstones.
  toJSON(): SerializedHnsw {
    const links: number[] = [];
    for (const node of this.links) {
      for (const level of node) links.push(level.length, ...level);
    }
    return {
      dim: this.dim, metric: this.metric, M: this.M, efConstruction: this.efConstruction,
      entry: this.entry, maxLevel: this.maxLevel, levels: this.levels, rngState: this.rngState,
      deleted: Array.from(this.deleted.subarray(0, this.levels.length)).flatMap((d, i) => (d ? [i] : [])),
      vectors: this.vectors.subarray(0, this.levels.length * this.dim), links: Int32Array.from(links),
    };
  }

  static fromJSON(data: SerializedHnsw): Hnsw {
    const index = new Hnsw({ dim: data.dim, metric: data.metric, M: data.M, efConstruction: data.efConstruction });
    const n = data.levels.length;
    while (index.deleted.length < n) index.grow();
    index.vectors.set(data.vectors.subarray(0, n * data.dim));
    index.levels = [...data.levels];
    let p = 0;
    index.links = data.levels.map((top) =>
      Array.from({ length: top + 1 }, () => {
        const count = data.links[p++];
        const level = Array.from(data.links.subarray(p, p + count));
        p += count;
        return level;
      }),
    );
    if (p !== data.links.length) throw new Error("corrupt index: link data does not match the levels");
    for (const i of data.deleted) index.deleted[i] = 1;
    index.entry = data.entry;
    index.maxLevel = data.maxLevel;
    index.live = n - data.deleted.length;
    index.rngState = data.rngState;
    return index;
  }
}

export interface SerializedHnsw {
  dim: number;
  metric: Metric;
  M: number;
  efConstruction: number;
  entry: number;
  maxLevel: number;
  levels: number[];
  rngState: number;
  deleted: number[];
  vectors: Float32Array;
  links: Int32Array;
}
