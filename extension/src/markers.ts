// Non-manual markers: the eyebrow and head movements that carry ASL grammar.
//
// ASL marks a yes/no question with raised eyebrows, a wh-question with lowered
// eyebrows and negation with a head shake. The dictionary clips are single signs
// with a neutral face, so these are worked out from the English sentence and
// added on top. Rule-based and not reviewed by an ASL signer: the marker covers
// the whole sentence (or, for negation, from the negative sign onwards), which is
// coarser than real signing.

import { FPS } from "./landmarks";

export type Brows = "raised" | "lowered" | null;

export interface Markers {
  brows: Brows;
  /** Frame from which the head shakes, or null for no negation. */
  shakeFrom: number | null;
}

/** What the renderer adds to a frame: brows in [-1 lowered, 1 raised], head turn in [-1, 1]. */
export interface Expression {
  brows: number;
  turn: number;
}

export const NEUTRAL: Expression = { brows: 0, turn: 0 };

const WH = "what|where|who|whom|whose|why|how|when|which";
const AUX = "is|are|am|was|were|do|does|did|can|could|will|would|should|shall|may|might|must|has|have|had|isn't|aren't|don't|doesn't|didn't|can't|won't";
const WH_START = new RegExp(`^(?:and |so |but |ok |okay |well |now )?(?:${WH})\\b`);
// Without a question mark (auto-generated captions), only an unmistakable opening counts.
const WH_QUESTION_START = new RegExp(`^(?:${WH})(?:'s| (?:${AUX}|many|much|long|often|about)\\b)`);
const YES_NO_START = new RegExp(`^(?:${AUX}) (?:you|we|i|they|he|she|it|there|this|that|anyone|anybody)\\b`);
const NEGATION = /\b(?:not|no|never|none|nothing|nobody|nowhere|neither|cannot)\b|n't\b/;
// Dictionary signs that are themselves negative.
const NEGATIVE_SIGN = /^(?:NOT|NO|NEVER|NONE|NOTHING|CANNOT|REFUSE|DONT|NOTATHING|NOTYET|NOTCARE|NOTMIND|NOTUNDERSTAND|NOTINTERESTED|NOTUSEDTO)/;

function tidy(english: string): string {
  return english.toLowerCase().replace(/’/g, "'").replace(/\s+/g, " ").trim();
}

export function browsFor(english: string): Brows {
  const text = tidy(english).replace(/^[^a-z]+/, "");
  // A sentence joined from several captions is judged by its last clause.
  if (/\?["')\]]*$/.test(text)) return WH_START.test(text) || new RegExp(`[,;:] (?:${WH})\\b[^,;:]*$`).test(text) ? "lowered" : "raised";
  if (/[.!]["')\]]*$/.test(text)) return null;
  if (WH_QUESTION_START.test(text)) return "lowered";
  return YES_NO_START.test(text) ? "raised" : null;
}

export function isNegated(english: string): boolean {
  return NEGATION.test(tidy(english));
}

/**
 * Markers for a sentence. `glosses` and `startFrames` (one per gloss, where its sign
 * begins) place the head shake; if no negative sign is found it covers the sentence.
 */
export function markersFor(english: string, glosses: string[], startFrames: number[]): Markers {
  let shakeFrom: number | null = null;
  if (isNegated(english)) {
    const at = glosses.findIndex((g) => NEGATIVE_SIGN.test(g));
    shakeFrom = at >= 0 ? startFrames[at] ?? 0 : 0;
  }
  return { brows: browsFor(english), shakeFrom };
}

const EASE = 0.2 * FPS;       // frames over which a marker comes on and goes off
const SHAKE_HZ = 1.6;         // head shakes per second
const SHAKE_LEAD = 0.15 * FPS; // the head starts turning just before the negative sign

const ramp = (frames: number) => Math.min(1, Math.max(0, frames / EASE));

/** The expression at a (fractional) frame of a sequence that is `length` frames long. */
export function expressionAt(markers: Markers | undefined, position: number, length: number): Expression {
  if (!markers || (!markers.brows && markers.shakeFrom === null)) return NEUTRAL;
  // Brows come on with the first sign and stay to the end: the held last frame keeps the question open.
  const brows = markers.brows ? (markers.brows === "raised" ? 1 : -1) * ramp(position + 1) : 0;
  let turn = 0;
  if (markers.shakeFrom !== null) {
    const since = position - (markers.shakeFrom - SHAKE_LEAD);
    const strength = Math.min(ramp(since), ramp(length - 1 - position));
    turn = strength * Math.sin((2 * Math.PI * SHAKE_HZ * since) / FPS);
  }
  return { brows, turn };
}
