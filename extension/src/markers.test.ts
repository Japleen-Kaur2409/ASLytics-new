import { describe, expect, it } from "vitest";
import { browsFor, expressionAt, isNegated, markersFor, NEUTRAL } from "./markers";

describe("eyebrows", () => {
  it("raises them for yes/no questions", () => {
    expect(browsFor("Do you like apples?")).toBe("raised");
    expect(browsFor("You went to the store?")).toBe("raised");
    expect(browsFor("is it going to rain tomorrow")).toBe("raised");
  });

  it("lowers them for wh-questions", () => {
    expect(browsFor("Where is the bathroom?")).toBe("lowered");
    expect(browsFor("So what does a model actually do?")).toBe("lowered");
    expect(browsFor("OK, what happens next?")).toBe("lowered");
    expect(browsFor("how many people came")).toBe("lowered");
    expect(browsFor("what's your name")).toBe("lowered");
  });

  it("leaves statements alone, even ones that open with a question word", () => {
    expect(browsFor("My name is Sam.")).toBeNull();
    expect(browsFor("What I mean is that it works.")).toBeNull();
    expect(browsFor("when the model is produced it sits in memory")).toBeNull();
    expect(browsFor("how to cook rice")).toBeNull();
    expect(browsFor("")).toBeNull();
  });
});

describe("negation", () => {
  it("spots negative words and contractions", () => {
    for (const text of ["I do not know", "A model doesn’t know how", "Never again", "There is nothing here", "No."]) {
      expect(isNegated(text)).toBe(true);
    }
    for (const text of ["I know now", "The north road is noisy", "Notice the knot"]) expect(isNegated(text)).toBe(false);
  });

  it("starts the head shake at the negative sign, or covers the sentence", () => {
    expect(markersFor("I don't like apples", ["ME", "DONTLIKE", "APPLE"], [0, 20, 45]).shakeFrom).toBe(20);
    expect(markersFor("I am not hungry", ["ME", "HUNGRY"], [0, 20]).shakeFrom).toBe(0);
    expect(markersFor("I am hungry", ["ME", "HUNGRY"], [0, 20])).toEqual({ brows: null, shakeFrom: null });
  });
});

describe("expression over time", () => {
  it("is neutral without markers", () => {
    expect(expressionAt(undefined, 5, 30)).toBe(NEUTRAL);
    expect(expressionAt({ brows: null, shakeFrom: null }, 5, 30)).toBe(NEUTRAL);
  });

  it("eases the brows on and holds them to the end", () => {
    const markers = { brows: "raised" as const, shakeFrom: null };
    expect(expressionAt(markers, 0, 60).brows).toBeGreaterThan(0);
    expect(expressionAt(markers, 0, 60).brows).toBeLessThan(1);
    expect(expressionAt(markers, 30, 60)).toEqual({ brows: 1, turn: 0 });
    expect(expressionAt(markers, 59, 60).brows).toBe(1);
    expect(expressionAt({ brows: "lowered", shakeFrom: null }, 30, 60).brows).toBe(-1);
  });

  it("shakes the head only from the negative sign, swinging both ways and settling at the end", () => {
    const markers = { brows: null, shakeFrom: 30 };
    expect(expressionAt(markers, 10, 90).turn).toBe(0);
    const turns = Array.from({ length: 50 }, (_, i) => expressionAt(markers, 32 + i, 90).turn);
    expect(Math.max(...turns)).toBeGreaterThan(0.8);
    expect(Math.min(...turns)).toBeLessThan(-0.8);
    expect(Math.abs(expressionAt(markers, 89, 90).turn)).toBeLessThan(1e-9);
  });
});
