// Tester feedback on signed captions. Entries stay in this browser (chrome.storage.local)
// until the tester exports them to a file; nothing is sent anywhere.

export interface FeedbackEntry {
  /** ISO time the feedback was given. */
  at: string;
  videoId: string;
  /** Seconds into the video. */
  time: number;
  /** Start time of the caption this is about, so it can be matched back to the caption track. */
  captionStart: number;
  english: string;
  /** The glosses that were signed, space-separated. */
  gloss: string;
  source: "model" | "lookup";
  rating: "up" | "down";
  /** True when the tester ticked "I sign ASL". Only these entries are used for training by default. */
  signer: boolean;
  /** What the tester says the gloss should have been (optional, thumbs-down only). */
  correction?: string;
}

const KEY = "aslytics-feedback";
const SIGNER_KEY = "aslytics-signer";

export async function loadIsSigner(): Promise<boolean> {
  return (await chrome.storage.local.get(SIGNER_KEY))[SIGNER_KEY] === true;
}

export async function saveIsSigner(value: boolean): Promise<void> {
  await chrome.storage.local.set({ [SIGNER_KEY]: value });
}

/** Tidy a typed correction: upper-case sign names, keep the lower-case fs- fingerspelling prefix. */
export function normalizeCorrection(text: string): string {
  return text
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .map((token) => (/^fs-/i.test(token) ? "fs-" + token.slice(3).toUpperCase() : token.toUpperCase()))
    .join(" ");
}

/** One JSON object per line, the format training/text2gloss/merge_feedback.py reads. */
export function toJsonLines(entries: FeedbackEntry[]): string {
  return entries.map((e) => JSON.stringify(e)).join("\n") + (entries.length ? "\n" : "");
}

export async function loadFeedback(): Promise<FeedbackEntry[]> {
  const stored = await chrome.storage.local.get(KEY);
  return Array.isArray(stored[KEY]) ? (stored[KEY] as FeedbackEntry[]) : [];
}

/** Append one entry; resolves to the new total. */
export async function saveFeedback(entry: FeedbackEntry): Promise<number> {
  const all = await loadFeedback();
  all.push(entry);
  await chrome.storage.local.set({ [KEY]: all });
  return all.length;
}

/** Save all feedback as a .jsonl file through the browser's normal download. */
export async function exportFeedback(): Promise<number> {
  const all = await loadFeedback();
  if (all.length === 0) return 0;
  const url = URL.createObjectURL(new Blob([toJsonLines(all)], { type: "application/x-ndjson" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `aslytics-feedback-${new Date().toISOString().slice(0, 10)}.jsonl`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return all.length;
}
