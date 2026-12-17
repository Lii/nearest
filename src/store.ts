// Keeps collections on disk, one file each, and writes them so a crash can
// never leave a half-written file: write a temporary file, flush it to disk,
// then rename it over the old one, which the filesystem does atomically.
//
//   "NRST" | u32 version | u32 header length | header JSON | padding to 4 | float32 vectors | int32 links

import { closeSync, fsyncSync, mkdirSync, openSync, readdirSync, readFileSync, renameSync, rmSync, writeSync } from "node:fs";
import { join } from "node:path";
import { Collection, type CollectionOptions, type SerializedCollection } from "./collection";

const MAGIC = "NRST";
const VERSION = 1;
const NAME = /^[A-Za-z0-9_-]{1,64}$/;

export function encode(collection: Collection): Uint8Array {
  const { index, ...rest } = collection.toJSON();
  const { vectors, links, ...indexRest } = index;
  const header = new TextEncoder().encode(
    JSON.stringify({ ...rest, index: indexRest, vectorCount: vectors.length, linkCount: links.length }),
  );
  const start = Math.ceil((12 + header.length) / 4) * 4;
  const bytes = new Uint8Array(start + vectors.length * 4 + links.length * 4);
  const view = new DataView(bytes.buffer);
  bytes.set(new TextEncoder().encode(MAGIC));
  view.setUint32(4, VERSION, true);
  view.setUint32(8, header.length, true);
  bytes.set(header, 12);
  let offset = start;
  for (const v of vectors) {
    view.setFloat32(offset, v, true);
    offset += 4;
  }
  for (const l of links) {
    view.setInt32(offset, l, true);
    offset += 4;
  }
  return bytes;
}

export function decode(bytes: Uint8Array): Collection {
  if (bytes.length < 12 || new TextDecoder().decode(bytes.subarray(0, 4)) !== MAGIC) throw new Error("not a nearest collection file");
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  if (view.getUint32(4, true) !== VERSION) throw new Error("unsupported collection file version");
  const headerLength = view.getUint32(8, true);
  if (bytes.length < 12 + headerLength) throw new Error("collection file is truncated");
  const header = JSON.parse(new TextDecoder().decode(bytes.subarray(12, 12 + headerLength)));
  const start = Math.ceil((12 + headerLength) / 4) * 4;
  if (bytes.length !== start + (header.vectorCount + header.linkCount) * 4) throw new Error("collection file is truncated");
  const vectors = new Float32Array(header.vectorCount);
  for (let i = 0; i < vectors.length; i++) vectors[i] = view.getFloat32(start + i * 4, true);
  const linkStart = start + vectors.length * 4;
  const links = new Int32Array(header.linkCount);
  for (let i = 0; i < links.length; i++) links[i] = view.getInt32(linkStart + i * 4, true);
  const data: SerializedCollection = {
    name: header.name, options: header.options, ids: header.ids, metadata: header.metadata,
    index: { ...header.index, vectors, links },
  };
  return Collection.fromJSON(data);
}

export class NotFoundError extends Error {}
export class ConflictError extends Error {}

export class Database {
  private readonly collections = new Map<string, Collection>();
  private readonly dirty = new Set<string>();

  // With no directory, nothing is persisted: handy for tests and throwaway use.
  constructor(private readonly dir: string | null = null) {
    if (!dir) return;
    mkdirSync(dir, { recursive: true });
    for (const file of readdirSync(dir)) {
      if (!file.endsWith(".nrst")) continue;
      const collection = decode(readFileSync(join(dir, file)));
      this.collections.set(collection.name, collection);
    }
  }

  list(): Collection[] {
    return [...this.collections.values()].sort((a, b) => a.name.localeCompare(b.name));
  }

  get(name: string): Collection {
    const collection = this.collections.get(name);
    if (!collection) throw new NotFoundError(`no collection named ${name}`);
    return collection;
  }

  create(name: string, options: CollectionOptions): Collection {
    if (!NAME.test(name)) throw new RangeError("collection names are 1 to 64 letters, digits, - or _");
    if (this.collections.has(name)) throw new ConflictError(`collection ${name} already exists`);
    const collection = new Collection(name, options);
    this.collections.set(name, collection);
    this.touch(name);
    return collection;
  }

  drop(name: string): void {
    this.get(name);
    this.collections.delete(name);
    this.dirty.delete(name);
    if (this.dir) rmSync(join(this.dir, `${name}.nrst`), { force: true });
  }

  touch(name: string): void {
    this.dirty.add(name);
  }

  // Writes every collection changed since the last flush.
  flush(): number {
    if (!this.dir) {
      this.dirty.clear();
      return 0;
    }
    let written = 0;
    for (const name of this.dirty) {
      const collection = this.collections.get(name);
      if (!collection) continue;
      const path = join(this.dir, `${name}.nrst`);
      const temp = `${path}.tmp`;
      const fd = openSync(temp, "w");
      try {
        writeSync(fd, encode(collection));
        fsyncSync(fd);
      } finally {
        closeSync(fd);
      }
      renameSync(temp, path);
      written++;
    }
    this.dirty.clear();
    return written;
  }

  get pending(): boolean {
    return this.dirty.size > 0;
  }
}
