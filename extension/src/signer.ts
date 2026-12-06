// Text -> pose sequence, and where in that sequence playback should be.

import { FPS, type Sequence } from "./landmarks";
import type { Lexicon } from "./lexicon";
import { GlossRepairer, WordLookup, type GlossResult } from "./gloss";
import { isSpelled, lettersOf, LETTER_PREFIX, spell } from "./fingerspell";
import { markersFor, type Markers } from "./markers";
import { stitch } from "./stitch";

const MAX_SPEEDUP = 1.8;

export interface Signed extends GlossResult {
  sequence: Sequence | null;
  /** "model" when the trained gloss model produced this, "lookup" for the word-by-word fallback. */
  source: "model" | "lookup";
  /** Eyebrow and head movement for the sentence; absent when nothing is signed. */
  markers?: Markers;
}

export class Signer {
  private lookup: WordLookup;
  private repairer: GlossRepairer;
  private cache = new Map<string, Signed>();

  constructor(private lexicon: Lexicon) {
    this.lookup = new WordLookup(lexicon.glosses);
    this.repairer = new GlossRepairer(lexicon.glosses);
  }

  private build(text: string, gloss: GlossResult, source: Signed["source"]): Signed {
    const letter = (l: string) => (this.lexicon.has(LETTER_PREFIX + l) ? this.lexicon.get(LETTER_PREFIX + l) : null);
    const signed: string[] = [];
    const clips = gloss.glosses.flatMap((g) => {
      const clip = isSpelled(g) ? spell(lettersOf(g), letter) : this.lexicon.get(g);
      if (clip) signed.push(g);
      return clip ? [clip] : [];
    });
    if (clips.length === 0) return { ...gloss, source, sequence: null };
    const startFrames: number[] = [];
    const sequence = stitch(clips, startFrames);
    return { ...gloss, source, sequence, markers: markersFor(text, signed, startFrames) };
  }

  /** Record the trained model's gloss for a caption; it replaces the fallback from then on. */
  setModelGloss(text: string, modelOutput: string): void {
    this.cache.set(text, this.build(text, this.repairer.repair(modelOutput, text), "model"));
  }

  hasModelGloss(text: string): boolean {
    return this.cache.get(text)?.source === "model";
  }

  sign(text: string): Signed {
    let result = this.cache.get(text);
    if (!result) {
      result = this.build(text, this.lookup.toGloss(text), "lookup");
      this.cache.set(text, result);
    }
    return result;
  }
}

/**
 * Frame position for a caption that has been on screen for `elapsed` seconds.
 * Signing plays at natural speed; if it would overrun the caption it speeds up,
 * to at most MAX_SPEEDUP, and holds the last frame once finished.
 */
export function framePosition(seq: Sequence, elapsed: number, captionDuration: number): number {
  const natural = seq.n / FPS;
  const speed = Math.min(MAX_SPEEDUP, Math.max(1, natural / Math.max(captionDuration, 0.1)));
  return Math.min(seq.n - 1, Math.max(0, elapsed * FPS * speed));
}
