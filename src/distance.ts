// Distances between vectors. Smaller always means closer, so the index can
// treat every metric the same way.

export type Metric = "cosine" | "dot" | "euclidean";

export const METRICS: readonly Metric[] = ["cosine", "dot", "euclidean"];

export function dot(a: Float32Array, b: Float32Array, aOffset = 0, bOffset = 0, n = a.length): number {
  let sum = 0;
  let i = 0;
  // Four accumulators break the dependency chain, which V8 turns into real speed.
  let s1 = 0, s2 = 0, s3 = 0;
  for (; i + 3 < n; i += 4) {
    sum += a[aOffset + i] * b[bOffset + i];
    s1 += a[aOffset + i + 1] * b[bOffset + i + 1];
    s2 += a[aOffset + i + 2] * b[bOffset + i + 2];
    s3 += a[aOffset + i + 3] * b[bOffset + i + 3];
  }
  for (; i < n; i++) sum += a[aOffset + i] * b[bOffset + i];
  return sum + s1 + s2 + s3;
}

export function squaredEuclidean(a: Float32Array, b: Float32Array, aOffset = 0, bOffset = 0, n = a.length): number {
  let sum = 0;
  for (let i = 0; i < n; i++) {
    const d = a[aOffset + i] - b[bOffset + i];
    sum += d * d;
  }
  return sum;
}

// Scales a vector to unit length in place. Cosine similarity is then a dot product.
export function normalize(v: Float32Array): Float32Array {
  const norm = Math.sqrt(dot(v, v));
  if (norm === 0) throw new RangeError("cannot normalise a zero vector");
  for (let i = 0; i < v.length; i++) v[i] /= norm;
  return v;
}

// A distance over vectors stored back to back in one buffer.
export type Distance = (a: Float32Array, aOffset: number, b: Float32Array, bOffset: number) => number;

export function distanceFor(metric: Metric, dim: number): Distance {
  switch (metric) {
    // Vectors are normalised on the way in, so 1 - dot is the cosine distance.
    case "cosine":
      return (a, ao, b, bo) => 1 - dot(a, b, ao, bo, dim);
    case "dot":
      return (a, ao, b, bo) => -dot(a, b, ao, bo, dim);
    case "euclidean":
      return (a, ao, b, bo) => squaredEuclidean(a, b, ao, bo, dim);
  }
}

// What a caller sees: a similarity where bigger is better for cosine and dot,
// and a real (not squared) distance for euclidean.
export function score(metric: Metric, distance: number): number {
  switch (metric) {
    case "cosine":
      return 1 - distance;
    case "dot":
      return -distance;
    case "euclidean":
      return Math.sqrt(Math.max(0, distance));
  }
}
