// FALLBACK English -> gloss step, used until the trained model has glossed a caption.
//
// This looks English words up in the sign dictionary one by one, in English word
// order. That is signed English at best, not ASL: it has no ASL grammar, does not
// fingerspell, and silently drops any word without a dictionary entry.
// The trained model's output is handled by GlossRepairer at the bottom of this file.

import { isSpelled, lettersOf, LETTER_PREFIX } from "./fingerspell";

const CONTRACTIONS: Record<string, string> = {
  "it's": "it is", "you're": "you are", "i'm": "i am", "don't": "do not", "can't": "can not",
  "they're": "they are", "i'll": "i will", "you'll": "you will", "we'll": "we will",
  "won't": "will not", "isn't": "is not", "aren't": "are not", "wasn't": "was not",
  "weren't": "were not", "doesn't": "does not", "didn't": "did not", "that's": "that is",
  "there's": "there is", "what's": "what is", "let's": "let us", "we're": "we are",
  "i've": "i have", "you've": "you have", "we've": "we have", "he's": "he is", "she's": "she is",
};

// Words ASL normally does not sign separately.
const DROPPED = new Set(["a", "an", "the", "is", "am", "are", "was", "were", "be", "been", "being", "to", "of", "do", "does", "did"]);

const PRONOUNS: Record<string, string> = { i: "ME", my: "MY", me: "ME", you: "YOU", your: "YOUR", we: "WE", us: "WE" };

/** Dictionary glosses to try for one English word, most likely first. */
function candidates(word: string): string[] {
  const out = [word];
  if (PRONOUNS[word]) out.unshift(PRONOUNS[word].toLowerCase());
  if (word.endsWith("ies")) out.push(word.slice(0, -3) + "y");
  if (word.endsWith("es")) out.push(word.slice(0, -2));
  if (word.endsWith("s")) out.push(word.slice(0, -1));
  if (word.endsWith("ing")) out.push(word.slice(0, -3), word.slice(0, -3) + "e");
  if (word.endsWith("ed")) out.push(word.slice(0, -2), word.slice(0, -1));
  // planned -> plann -> plan, running -> runn -> run
  for (const w of [...out]) if (/([a-z])\1$/.test(w)) out.push(w.slice(0, -1));
  return out.map((w) => w.toUpperCase());
}

export interface GlossResult {
  glosses: string[];
  /** English words that had no dictionary entry and were dropped. */
  missing: string[];
}

export class WordLookup {
  private byName = new Map<string, string>();

  constructor(dictionaryGlosses: string[]) {
    dictionaryGlosses = dictionaryGlosses.filter((g) => !isSpelled(g));
    // ASL Citizen names variants APPLE, APPLE2... Prefer the unnumbered one, else the lowest number.
    for (const gloss of [...dictionaryGlosses].sort()) {
      const base = gloss.replace(/[^A-Z]/g, "");
      if (base && !this.byName.has(base)) this.byName.set(base, gloss);
    }
    for (const gloss of dictionaryGlosses) {
      if (/^[A-Z]+$/.test(gloss)) this.byName.set(gloss, gloss);
    }
  }

  toGloss(text: string): GlossResult {
    const words = text
      .toLowerCase()
      .replace(/’/g, "'")
      .split(/\s+/)
      .flatMap((w) => (CONTRACTIONS[w.replace(/[^a-z']/g, "")] ?? w).split(" "))
      .map((w) => w.replace(/[^a-z]/g, ""))
      .filter((w) => w && !DROPPED.has(w));
    const glosses: string[] = [];
    const missing: string[] = [];
    for (const word of words) {
      const hit = candidates(word).map((c) => this.byName.get(c)).find(Boolean);
      if (hit) glosses.push(hit);
      else missing.push(word);
    }
    return { glosses, missing };
  }
}

// --- Trained model output -> signs the avatar can perform -------------------

const ALIASES: Record<string, string> = {
  I: "ME", IT: "THIS/IT", THIS: "THIS/IT", SHE: "HE", HER: "HE", HIM: "HE",
  THING: "THINGS", HAND: "HANDS", EYE: "EYES", SAY: "TELL", LOOK: "LOOKAT",
};

// Unknown words are fingerspelled within these lengths: one letter is noise, and a very
// long word cannot be spelled in the time a caption is on screen.
const MIN_SPELLED = 2, MAX_SPELLED = 12;

// --- Fingerspelling repair. Mirrors repair_spelling in training/text2gloss/glossdata.py. ---

const MAX_SPELLING_ERROR = 0.4; // share of letters that may differ and still count as the same word
const KEEP_UNMATCHED = 3;       // a short spelling with no match is kept (OK, TV); a long one is noise

function editDistance(a: string, b: string): number {
  let previous = Array.from({ length: b.length + 1 }, (_, j) => j);
  for (let i = 1; i <= a.length; i++) {
    const current = [i];
    for (let j = 1; j <= b.length; j++) {
      current.push(Math.min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1)));
    }
    previous = current;
  }
  return previous[b.length];
}

/** The words of a sentence as they would be fingerspelled: capitals, letters only, two or more. */
export function sourceWords(english: string): string[] {
  return english
    .toUpperCase()
    .split(/[\s\-/]+/)
    .map((w) => w.replace(/[^A-Z]/g, ""))
    .filter((w) => w.length >= 2);
}

/**
 * The word from the sentence that a fingerspelled token most likely means. The model
 * spells from memory and garbles long or rare words (INDEFENSE for "inference");
 * fingerspelled words are almost always copied from the sentence, so the nearest
 * source word is used. Null when nothing is close and the token is too long to be a
 * deliberate abbreviation.
 */
export function repairSpelling(letters: string, words: string[]): string | null {
  if (!letters || words.includes(letters)) return letters || null;
  let best: string | null = null, bestScore = MAX_SPELLING_ERROR;
  for (const word of words) {
    if (letters.length >= 3 && word.startsWith(letters)) return word;
    const score = editDistance(letters, word) / Math.max(letters.length, word.length);
    if (score < bestScore || (score === bestScore && best === null)) {
      best = word;
      bestScore = score;
    }
  }
  if (best !== null && bestScore <= MAX_SPELLING_ERROR) return best;
  return letters.length <= KEEP_UNMATCHED ? letters : null;
}

/**
 * The gloss model mostly writes exact dictionary entries, but sometimes a near
 * miss (APPLE1 when only APPLE exists, "Bike"). This maps what it can onto real
 * signs. Fingerspelled words (fs-NAME) are kept as "fs-NAME" when the dictionary has
 * every letter they need, and reported as missing otherwise. Any other word with no
 * sign is fingerspelled too, if it is a sensible length and its letters are available.
 */
export class GlossRepairer {
  private vocabulary: Set<string>;
  private variants = new Map<string, string>();

  private letters: Set<string>;

  constructor(dictionaryGlosses: string[]) {
    this.letters = new Set(dictionaryGlosses.filter(isSpelled).map(lettersOf));
    dictionaryGlosses = dictionaryGlosses.filter((g) => !isSpelled(g));
    this.vocabulary = new Set(dictionaryGlosses);
    // APPLE before APPLE2, WANT1 before WANT2.
    for (const gloss of [...dictionaryGlosses].sort((a, b) => a.length - b.length || a.localeCompare(b))) {
      const base = gloss.replace(/[^A-Z]/g, "");
      if (base && !this.variants.has(base)) this.variants.set(base, gloss);
    }
  }

  /**
   * @param english the sentence the model was given. When present, fingerspelled words
   *   are checked against it, because the model garbles long or rare spellings.
   */
  repair(modelOutput: string, english?: string): GlossResult {
    const glosses: string[] = [];
    const missing: string[] = [];
    const words = english === undefined ? null : sourceWords(english);
    const spelling = (letters: string) => (words ? repairSpelling(letters, words) : letters);
    for (const raw of modelOutput.split(/\s+/)) {
      if (!raw) continue;
      if (raw.toLowerCase().startsWith(LETTER_PREFIX)) {
        const letters = spelling(lettersOf(raw));
        if (letters && [...letters].every((l) => this.letters.has(l))) glosses.push(LETTER_PREFIX + letters);
        else missing.push(raw.slice(LETTER_PREFIX.length).toLowerCase());
        continue;
      }
      const token = raw.toUpperCase();
      const hit = this.vocabulary.has(token)
        ? token
        : ALIASES[token] && this.vocabulary.has(ALIASES[token])
          ? ALIASES[token]
          : this.variants.get(token.replace(/[^A-Z]/g, ""));
      if (hit) {
        glosses.push(hit);
        continue;
      }
      // A word with no sign (a name, a technical term) is spelled out rather than lost.
      const letters = spelling(token.replace(/[^A-Z]/g, "")) ?? "";
      const spellable =
        letters.length >= MIN_SPELLED && letters.length <= MAX_SPELLED && [...letters].every((l) => this.letters.has(l));
      if (spellable) glosses.push(LETTER_PREFIX + letters);
      else missing.push(raw.toLowerCase());
    }
    return { glosses, missing };
  }
}
