// Fingerspelling: turn a word into one pose sequence, letter by letter.
//
// The dictionary pack carries one short clip per letter under "fs-A" ... "fs-Z"
// (built by `aslytics fingerspelling`; synthetic, not reviewed by an ASL signer).

import { FRAME_SIZE, HAND_POINTS, RIGHT_HAND, type Sequence } from "./landmarks";

export const LETTER_PREFIX = "fs-"; // must match pipeline/aslytics/export.py
const BRIDGE = 2;             // interpolated frames between letters
const DOUBLE_SHIFT = -0.08;   // a repeated letter slides outwards (the signer's right) so it reads as two
const R_WRIST = 5;

export const isSpelled = (gloss: string) => gloss.startsWith(LETTER_PREFIX);

/** "fs-O'Brien" -> "OBRIEN". Empty when nothing spellable is left. */
export function lettersOf(token: string): string {
  return token.slice(LETTER_PREFIX.length).toUpperCase().replace(/[^A-Z]/g, "");
}

function shiftRightHand(clip: Sequence, dx: number): Sequence {
  const frames = clip.frames.slice();
  for (let t = 0; t < clip.n; t++) {
    frames[t * FRAME_SIZE + R_WRIST * 3] += dx;
    for (let p = 0; p < HAND_POINTS; p++) frames[t * FRAME_SIZE + (RIGHT_HAND + p) * 3] += dx;
  }
  return { frames, n: clip.n };
}

/** One sequence spelling `letters`, or null if any letter has no clip. */
export function spell(letters: string, letterClip: (letter: string) => Sequence | null): Sequence | null {
  const clips: Sequence[] = [];
  for (let i = 0; i < letters.length; i++) {
    const clip = letterClip(letters[i]);
    if (!clip || clip.n === 0) return null;
    clips.push(i > 0 && letters[i] === letters[i - 1] ? shiftRightHand(clip, DOUBLE_SHIFT) : clip);
  }
  if (clips.length === 0) return null;
  const total = clips.reduce((sum, c) => sum + c.n, 0) + BRIDGE * (clips.length - 1);
  const out = new Float32Array(total * FRAME_SIZE);
  let cursor = 0;
  clips.forEach((clip, i) => {
    out.set(clip.frames, cursor);
    cursor += clip.frames.length;
    if (i === clips.length - 1) return;
    const a = clip.frames.subarray((clip.n - 1) * FRAME_SIZE);
    const b = clips[i + 1].frames.subarray(0, FRAME_SIZE);
    for (let g = 1; g <= BRIDGE; g++) {
      const w = g / (BRIDGE + 1);
      for (let k = 0; k < FRAME_SIZE; k++) out[cursor + k] = a[k] * (1 - w) + b[k] * w;
      cursor += FRAME_SIZE;
    }
  });
  return { frames: out, n: total };
}
