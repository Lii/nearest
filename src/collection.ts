// A named set of points: an id, a vector and optional metadata each. The HNSW
// index works on dense internal numbers; this layer maps them to the caller's ids,
// handles updates, and evaluates metadata filters.

import { METRICS, score, type Metric } from "./distance";
import { Hnsw, type SerializedHnsw } from "./hnsw";

export type Metadata = Record<string, unknown>;

export interface Point {
  id: string;
  vector: number[];
  metadata?: Metadata;
}

export interface Match {
  id: string;
  score: number;
  metadata: Metadata | null;
}

// { genre: "jazz" }, { year: { $gte: 1990 } }, { tag: { $in: ["a", "b"] } }.
// Every condition must hold.
export type Filter = Record<string, unknown>;

export interface CollectionOptions {
  dim: number;
  metric?: Metric;
  M?: number;
  efConstruction?: number;
}

const OPERATORS = new Set(["$eq", "$ne", "$gt", "$gte", "$lt", "$lte", "$in", "$nin"]);

export class FilterError extends Error {}

// Turns a filter object into a predicate once, so it is not re-parsed for every node.
export function compileFilter(filter: Filter): (metadata: Metadata | null) => boolean {
  if (typeof filter !== "object" || filter === null || Array.isArray(filter)) throw new FilterError("filter must be an object");
  const tests = Object.entries(filter).map(([field, condition]) => {
    const conditions =
      typeof condition === "object" && condition !== null && !Array.isArray(condition)
        ? Object.entries(condition)
        : [["$eq", condition] as const];
    for (const [op, value] of conditions) {
      if (!OPERATORS.has(op)) throw new FilterError(`unknown operator ${op} on ${field}`);
      if ((op === "$in" || op === "$nin") && !Array.isArray(value)) throw new FilterError(`${op} on ${field} needs an array`);
    }
    return (metadata: Metadata | null) => {
      const actual = metadata?.[field];
      return conditions.every(([op, expected]) => {
        switch (op) {
          case "$eq": return actual === expected;
          case "$ne": return actual !== expected;
          case "$in": return (expected as unknown[]).includes(actual);
          case "$nin": return !(expected as unknown[]).includes(actual);
          default: {
            // Ranges only compare like with like: numbers with numbers, strings with strings.
            if (typeof actual !== typeof expected || (typeof actual !== "number" && typeof actual !== "string")) return false;
            const a = actual as number | string, e = expected as number | string;
            return op === "$gt" ? a > e : op === "$gte" ? a >= e : op === "$lt" ? a < e : a <= e;
          }
        }
      });
    };
  });
  return (metadata) => tests.every((test) => test(metadata));
}

export class Collection {
  private index: Hnsw;
  private ids: string[] = [];
  private metadata: (Metadata | null)[] = [];
  private byId = new Map<string, number>();

  constructor(readonly name: string, readonly options: CollectionOptions) {
    if (options.metric !== undefined && !METRICS.includes(options.metric)) {
      throw new RangeError(`metric must be one of ${METRICS.join(", ")}`);
    }
    this.index = new Hnsw(options);
  }

  get dim(): number {
    return this.index.dim;
  }

  get metric(): Metric {
    return this.index.metric;
  }

  get count(): number {
    return this.byId.size;
  }

  // Inserts new points and replaces existing ones with the same id.
  upsert(points: readonly Point[]): number {
    // Check the whole batch first, so a bad point cannot leave half of it written.
    for (const point of points) {
      if (point.vector.length !== this.dim) throw new RangeError(`point ${point.id}: expected ${this.dim} dimensions`);
      if (!point.vector.every(Number.isFinite)) throw new RangeError(`point ${point.id}: values must be finite numbers`);
      if (this.metric === "cosine" && point.vector.every((v) => v === 0)) throw new RangeError(`point ${point.id}: zero vector`);
    }
    for (const point of points) {
      const old = this.byId.get(point.id);
      const index = this.index.add(point.vector);
      if (old !== undefined) this.index.remove(old);
      this.ids[index] = point.id;
      this.metadata[index] = point.metadata ?? null;
      this.byId.set(point.id, index);
    }
    // Replaced points leave tombstones behind; rebuild once they are half the index.
    if (this.index.length > 64 && this.index.size < this.index.length / 2) this.compact();
    return points.length;
  }

  delete(id: string): boolean {
    const index = this.byId.get(id);
    if (index === undefined) return false;
    this.index.remove(index);
    this.byId.delete(id);
    this.metadata[index] = null;
    return true;
  }

  get(id: string): { id: string; vector: number[]; metadata: Metadata | null } | null {
    const index = this.byId.get(id);
    if (index === undefined) return null;
    return { id, vector: Array.from(this.index.vector(index)), metadata: this.metadata[index] };
  }

  query(vector: number[], k = 10, options: { ef?: number; filter?: Filter } = {}): Match[] {
    const test = options.filter ? compileFilter(options.filter) : null;
    const hits = this.index.search(vector, k, {
      ef: options.ef,
      filter: test ? (i) => test(this.metadata[i]) : undefined,
    });
    return hits.map((hit) => ({
      id: this.ids[hit.index],
      score: score(this.metric, hit.distance),
      metadata: this.metadata[hit.index],
    }));
  }

  // Rebuilds the index from live points only, dropping every tombstone.
  compact(): void {
    const live = [...this.byId.entries()].sort((a, b) => a[1] - b[1]);
    const old = this.index;
    const metadata = this.metadata;
    this.index = new Hnsw(this.options);
    this.ids = [];
    this.metadata = [];
    this.byId = new Map();
    for (const [id, index] of live) {
      const fresh = this.index.add(old.vector(index));
      this.ids[fresh] = id;
      this.metadata[fresh] = metadata[index];
      this.byId.set(id, fresh);
    }
  }

  stats() {
    return { name: this.name, dim: this.dim, metric: this.metric, count: this.count, index: this.index.stats() };
  }

  toJSON(): SerializedCollection {
    return { name: this.name, options: this.options, ids: this.ids, metadata: this.metadata, index: this.index.toJSON() };
  }

  static fromJSON(data: SerializedCollection): Collection {
    const collection = new Collection(data.name, data.options);
    collection.index = Hnsw.fromJSON(data.index);
    collection.ids = data.ids;
    collection.metadata = data.metadata;
    data.ids.forEach((id, index) => {
      if (id !== undefined && id !== null && !collection.index.isDeleted(index)) collection.byId.set(id, index);
    });
    return collection;
  }
}

export interface SerializedCollection {
  name: string;
  options: CollectionOptions;
  ids: string[];
  metadata: (Metadata | null)[];
  index: SerializedHnsw;
}
