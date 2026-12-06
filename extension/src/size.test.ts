import { describe, expect, it } from "vitest";
import { DEFAULT_WIDTH, fitSize, MAX_WIDTH, MIN_WIDTH } from "./size";

describe("fitSize", () => {
  it("keeps a 4:5 figure when there is room", () => {
    expect(fitSize(320, 1440, 900)).toEqual({ width: 320, height: 400 });
    expect(fitSize(440, 1440, 900)).toEqual({ width: 440, height: 550 });
  });

  it("stays between the smallest and largest width", () => {
    expect(fitSize(50, 1440, 900).width).toBe(MIN_WIDTH);
    expect(fitSize(5000, 3000, 2000).width).toBe(MAX_WIDTH);
  });

  it("does not grow past what the window can show", () => {
    const { width, height } = fitSize(700, 1440, 800);
    expect(height).toBeLessThanOrEqual(500);
    expect(width).toBe(400);
    expect(fitSize(700, 500, 2000).width).toBe(452);
  });

  it("flattens the figure on a very short window", () => {
    expect(fitSize(320, 1440, 500)).toEqual({ width: MIN_WIDTH, height: 200 });
    expect(fitSize(320, 1440, 380)).toEqual({ width: MIN_WIDTH, height: 140 });
  });

  it("falls back to the default for a bad stored value", () => {
    expect(fitSize(Number.NaN, 1440, 900).width).toBe(DEFAULT_WIDTH);
  });
});
