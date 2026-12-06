// Join dictionary signs into one sequence. Follows pipeline/aslytics/stitch.py,
// minus trimming (the dictionary pack is already trimmed to the signing itself), and
// with transitions that ease in and out and last as long as the hands have to travel.

import { FACE, FPS, FRAME_SIZE, LEFT_HAND, RIGHT_HAND, type Sequence } from "./landmarks";

const JOIN_WINDOW = 0.3; // seconds searched at each end for the best join
// A transition lasts as long as the further-moving wrist needs at HAND_SPEED, within these bounds.
const MIN_TRANSITION = 0.13, MAX_TRANSITION = 0.4; // seconds
const HAND_SPEED = 4; // shoulder widths per second
const MATCH_SIZE = FACE * 3; // match on body and hands only; the face barely moves

/** [last frame to keep from a (exclusive), first frame to keep from b]. */
export function bestJoin(a: Sequence, b: Sequence): [number, number] {
  const na = Math.max(1, Math.ceil(Math.min(JOIN_WINDOW * FPS, a.n * JOIN_WINDOW)));
  const nb = Math.max(1, Math.ceil(Math.min(JOIN_WINDOW * FPS, b.n * JOIN_WINDOW)));
  let best = Infinity, bestI = a.n - 1, bestJ = 0;
  for (let i = a.n - na; i < a.n; i++) {
    for (let j = 0; j < nb; j++) {
      let d = 0;
      const oa = i * FRAME_SIZE, ob = j * FRAME_SIZE;
      for (let k = 0; k < MATCH_SIZE; k++) {
        const diff = a.frames[oa + k] - b.frames[ob + k];
        d += diff * diff;
      }
      if (d < best) { best = d; bestI = i; bestJ = j; }
    }
  }
  return [bestI + 1, bestJ];
}

/** Three-frame linear smoothing of body and hands (same as scipy's savgol_filter(x, 3, 1)). */
function smooth(frames: Float32Array, n: number): void {
  if (n < 3) return;
  const src = frames.slice();
  const at = (t: number, k: number) => src[t * FRAME_SIZE + k];
  for (let k = 0; k < MATCH_SIZE; k++) {
    frames[k] = (5 * at(0, k) + 2 * at(1, k) - at(2, k)) / 6;
    for (let t = 1; t < n - 1; t++) frames[t * FRAME_SIZE + k] = (at(t - 1, k) + at(t, k) + at(t + 1, k)) / 3;
    frames[(n - 1) * FRAME_SIZE + k] = (5 * at(n - 1, k) + 2 * at(n - 2, k) - at(n - 3, k)) / 6;
  }
}

/** How far the further-moving wrist travels between two frames, in shoulder widths. */
function wristTravel(a: Float32Array, b: Float32Array): number {
  return Math.max(
    ...[LEFT_HAND, RIGHT_HAND].map((p) => Math.hypot(a[p * 3] - b[p * 3], a[p * 3 + 1] - b[p * 3 + 1], a[p * 3 + 2] - b[p * 3 + 2])),
  );
}

/**
 * Join clips into one sequence. If `startFrames` is given it receives the frame at which
 * each clip begins in the result.
 */
export function stitch(clips: Sequence[], startFrames?: number[]): Sequence {
  if (clips.length === 0) throw new Error("No clips to stitch");
  if (clips.some((c) => c.n === 0)) throw new Error("Cannot stitch an empty clip");
  startFrames?.push(0);
  if (clips.length === 1) return clips[0];

  const starts = clips.map(() => 0);
  const ends = clips.map((c) => c.n);
  for (let i = 0; i < clips.length - 1; i++) {
    const [end, nextStart] = bestJoin(clips[i], clips[i + 1]);
    ends[i] = Math.max(end, starts[i] + 1);
    starts[i + 1] = nextStart;
  }

  const lastOf = (i: number) => clips[i].frames.subarray((ends[i] - 1) * FRAME_SIZE, ends[i] * FRAME_SIZE);
  const firstOf = (i: number) => clips[i].frames.subarray(starts[i] * FRAME_SIZE, (starts[i] + 1) * FRAME_SIZE);
  const gaps = clips.slice(1).map((_, i) => {
    const seconds = Math.min(MAX_TRANSITION, Math.max(MIN_TRANSITION, wristTravel(lastOf(i), firstOf(i + 1)) / HAND_SPEED));
    return Math.max(1, Math.round(seconds * FPS));
  });
  const total = clips.reduce((sum, _, i) => sum + ends[i] - starts[i], 0) + gaps.reduce((sum, g) => sum + g, 0);
  const out = new Float32Array(total * FRAME_SIZE);
  let cursor = 0;
  clips.forEach((clip, i) => {
    const part = clip.frames.subarray(starts[i] * FRAME_SIZE, ends[i] * FRAME_SIZE);
    out.set(part, cursor);
    cursor += part.length;
    if (i === clips.length - 1) return;
    const a = lastOf(i), b = firstOf(i + 1), gap = gaps[i];
    for (let g = 1; g <= gap; g++) {
      // Ease in and out: hands leave one sign and arrive at the next gently, moving fastest midway.
      const u = g / (gap + 1), w = u * u * (3 - 2 * u);
      for (let k = 0; k < FRAME_SIZE; k++) out[cursor + k] = a[k] * (1 - w) + b[k] * w;
      cursor += FRAME_SIZE;
    }
    startFrames?.push(cursor / FRAME_SIZE);
  });
  smooth(out, total);
  return { frames: out, n: total };
}
