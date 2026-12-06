import { describe, expect, it } from "vitest";
import { DEFAULT_WIDTH, fitPosition, fitSize, MAX_WIDTH, MIN_WIDTH } from "./size";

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

describe("fitPosition", () => {
  const panel = { width: 320, height: 540 };

  it("leaves a position alone when the overlay fits there", () => {
    expect(fitPosition({ right: 24, bottom: 96 }, panel, 1440, 900)).toEqual({ right: 24, bottom: 96 });
    expect(fitPosition({ right: 700, bottom: 200 }, panel, 1440, 900)).toEqual({ right: 700, bottom: 200 });
  });

  it("pulls the overlay back inside every edge of the window", () => {
    expect(fitPosition({ right: -80, bottom: -50 }, panel, 1440, 900)).toEqual({ right: 0, bottom: 0 });
    expect(fitPosition({ right: 5000, bottom: 5000 }, panel, 1440, 900)).toEqual({ right: 1120, bottom: 360 });
  });

  it("copes with a window smaller than the overlay and with bad stored values", () => {
    expect(fitPosition({ right: 40, bottom: 40 }, panel, 300, 400)).toEqual({ right: 0, bottom: 0 });
    expect(fitPosition({ right: Number.NaN, bottom: 10 }, panel, 1440, 900)).toEqual({ right: 0, bottom: 10 });
  });
});
