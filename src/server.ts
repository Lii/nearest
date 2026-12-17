// The HTTP API. JSON in, JSON out.
//
//   GET    /collections                       list collections
//   PUT    /collections/:name                 create { dim, metric?, M?, efConstruction? }
//   GET    /collections/:name                 stats
//   DELETE /collections/:name                 drop
//   POST   /collections/:name/points          upsert { points: [{ id, vector, metadata? }] }
//   GET    /collections/:name/points/:id      fetch one point
//   DELETE /collections/:name/points/:id      delete one point
//   POST   /collections/:name/query           { vector, k?, ef?, filter? } -> { matches, tookMs }

import { timingSafeEqual } from "node:crypto";
import { createServer, type IncomingMessage, type Server, type ServerResponse } from "node:http";
import { FilterError, type Point } from "./collection";
import { METRICS, type Metric } from "./distance";
import { ConflictError, NotFoundError, type Database } from "./store";

const MAX_BODY = 16 * 1024 * 1024;
const MAX_POINTS = 1000;
const MAX_DIM = 4096;

class HttpError extends Error {
  constructor(readonly status: number, message: string) {
    super(message);
  }
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

function int(value: unknown, name: string, min: number, max: number, fallback?: number): number {
  if (value === undefined && fallback !== undefined) return fallback;
  if (typeof value !== "number" || !Number.isInteger(value) || value < min || value > max) {
    throw new HttpError(400, `${name} must be a whole number from ${min} to ${max}`);
  }
  return value;
}

function vector(value: unknown, name: string): number[] {
  if (!Array.isArray(value) || value.length === 0 || value.length > MAX_DIM || !value.every((v) => typeof v === "number")) {
    throw new HttpError(400, `${name} must be an array of numbers`);
  }
  return value as number[];
}

async function readJson(req: IncomingMessage): Promise<Record<string, unknown>> {
  const chunks: Buffer[] = [];
  let size = 0;
  for await (const chunk of req) {
    size += (chunk as Buffer).length;
    if (size > MAX_BODY) throw new HttpError(413, "request body is too large");
    chunks.push(chunk as Buffer);
  }
  let body: unknown;
  try {
    body = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
  } catch {
    throw new HttpError(400, "body must be valid JSON");
  }
  if (!isObject(body)) throw new HttpError(400, "body must be a JSON object");
  return body;
}

function parsePoints(body: Record<string, unknown>): Point[] {
  const points = body.points;
  if (!Array.isArray(points) || points.length === 0 || points.length > MAX_POINTS) {
    throw new HttpError(400, `points must be an array of 1 to ${MAX_POINTS} points`);
  }
  return points.map((raw, i) => {
    if (!isObject(raw)) throw new HttpError(400, `points[${i}] must be an object`);
    if (typeof raw.id !== "string" || raw.id.length === 0 || raw.id.length > 256) {
      throw new HttpError(400, `points[${i}].id must be a string of 1 to 256 characters`);
    }
    if (raw.metadata !== undefined && !isObject(raw.metadata)) throw new HttpError(400, `points[${i}].metadata must be an object`);
    return { id: raw.id, vector: vector(raw.vector, `points[${i}].vector`), metadata: raw.metadata as Point["metadata"] };
  });
}

export interface ServerOptions {
  // When set, every request needs "Authorization: Bearer <apiKey>".
  apiKey?: string;
}

export function createApp(db: Database, options: ServerOptions = {}): Server {
  const expected = options.apiKey ? Buffer.from(`Bearer ${options.apiKey}`) : null;

  function authorised(req: IncomingMessage): boolean {
    if (!expected) return true;
    const given = Buffer.from(req.headers.authorization ?? "");
    // Constant-time, so response timing does not leak how much of the key matched.
    return given.length === expected.length && timingSafeEqual(given, expected);
  }

  async function route(req: IncomingMessage, res: ServerResponse): Promise<unknown> {
    const parts = new URL(req.url ?? "/", "http://localhost").pathname.split("/").filter(Boolean).map(decodeURIComponent);
    const method = req.method ?? "GET";
    if (parts.length === 1 && parts[0] === "health") return { ok: true };
    if (!authorised(req)) throw new HttpError(401, "missing or wrong API key");
    if (parts[0] !== "collections") throw new HttpError(404, "not found");

    if (parts.length === 1 && method === "GET") return { collections: db.list().map((c) => c.stats()) };
    const name = parts[1];
    if (parts.length === 2) {
      if (method === "PUT") {
        const body = await readJson(req);
        const metric = body.metric ?? "cosine";
        if (!METRICS.includes(metric as Metric)) throw new HttpError(400, `metric must be one of ${METRICS.join(", ")}`);
        const collection = db.create(name, {
          dim: int(body.dim, "dim", 1, MAX_DIM),
          metric: metric as Metric,
          M: int(body.M, "M", 2, 64, 16),
          efConstruction: int(body.efConstruction, "efConstruction", 8, 1000, 200),
        });
        res.statusCode = 201;
        return collection.stats();
      }
      if (method === "GET") return db.get(name).stats();
      if (method === "DELETE") {
        db.drop(name);
        return { deleted: name };
      }
    }
    const collection = db.get(name);
    if (parts[2] === "points" && parts.length === 3 && method === "POST") {
      const upserted = collection.upsert(parsePoints(await readJson(req)));
      db.touch(name);
      return { upserted, count: collection.count };
    }
    if (parts[2] === "points" && parts.length === 4) {
      if (method === "GET") {
        const point = collection.get(parts[3]);
        if (!point) throw new HttpError(404, `no point with id ${parts[3]}`);
        return point;
      }
      if (method === "DELETE") {
        if (!collection.delete(parts[3])) throw new HttpError(404, `no point with id ${parts[3]}`);
        db.touch(name);
        return { deleted: parts[3] };
      }
    }
    if (parts[2] === "query" && parts.length === 3 && method === "POST") {
      const body = await readJson(req);
      const query = vector(body.vector, "vector");
      if (query.length !== collection.dim) throw new HttpError(400, `vector must have ${collection.dim} dimensions`);
      if (body.filter !== undefined && !isObject(body.filter)) throw new HttpError(400, "filter must be an object");
      const started = performance.now();
      const matches = collection.query(query, int(body.k, "k", 1, 1000, 10), {
        ef: int(body.ef, "ef", 1, 10000, 64),
        filter: body.filter as Record<string, unknown> | undefined,
      });
      return { matches, tookMs: Number((performance.now() - started).toFixed(3)) };
    }
    throw new HttpError(405, "method not allowed");
  }

  return createServer((req, res) => {
    route(req, res)
      .then((body) => send(res, res.statusCode === 201 ? 201 : 200, body))
      .catch((error: unknown) => {
        if (error instanceof HttpError) return send(res, error.status, { error: error.message });
        if (error instanceof NotFoundError) return send(res, 404, { error: error.message });
        if (error instanceof ConflictError) return send(res, 409, { error: error.message });
        if (error instanceof RangeError || error instanceof FilterError) return send(res, 400, { error: error.message });
        console.error(error);
        send(res, 500, { error: "internal error" });
      });
  });
}

function send(res: ServerResponse, status: number, body: unknown): void {
  res.writeHead(status, { "content-type": "application/json; charset=utf-8" });
  res.end(JSON.stringify(body));
}
