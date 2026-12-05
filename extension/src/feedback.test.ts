import { describe, expect, it } from "vitest";
import { normalizeCorrection, toJsonLines, type FeedbackEntry } from "./feedback";

describe("feedback", () => {
  it("upper-cases sign names and keeps the fs- prefix lower-case", () => {
    expect(normalizeCorrection("  bathroom   where ")).toBe("BATHROOM WHERE");
    expect(normalizeCorrection("me name FS-kerri this/it")).toBe("ME NAME fs-KERRI THIS/IT");
    expect(normalizeCorrection("   ")).toBe("");
  });

  it("writes one JSON object per line", () => {
    const entry: FeedbackEntry = {
      at: "2026-12-05T00:00:00.000Z", videoId: "abc", time: 1.5, captionStart: 1.2, english: "Where is the bathroom?",
      gloss: "BATHROOM WHERE", source: "model", rating: "up", signer: true,
    };
    const lines = toJsonLines([entry, { ...entry, rating: "down", correction: "WHERE BATHROOM" }]).trimEnd().split("\n");
    expect(lines).toHaveLength(2);
    expect(JSON.parse(lines[1]).correction).toBe("WHERE BATHROOM");
    expect(toJsonLines([])).toBe("");
  });
});
