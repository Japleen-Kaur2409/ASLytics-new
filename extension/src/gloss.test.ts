import { describe, expect, it } from "vitest";
import { GlossRepairer } from "./gloss";

describe("words the model writes that have no sign", () => {
  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("").map((l) => `fs-${l}`);
  const repairer = new GlossRepairer(["MODEL", "KNOW", "NOT", "APPLE", ...letters]);

  it("are fingerspelled instead of dropped", () => {
    expect(repairer.repair("MODEL KNOW TOKENIZATION")).toEqual({ glosses: ["MODEL", "KNOW", "fs-TOKENIZATION"], missing: [] });
    expect(repairer.repair("gpu-4 KNOW").glosses).toEqual(["fs-GPU", "KNOW"]);
  });

  it("still prefer a real sign or a near miss", () => {
    expect(repairer.repair("APPLE1 model").glosses).toEqual(["APPLE", "MODEL"]);
  });

  it("are left out when too short or too long to spell", () => {
    expect(repairer.repair("KNOW x ELECTROENCEPHALOGRAPHY")).toEqual({ glosses: ["KNOW"], missing: ["x", "electroencephalography"] });
  });

  it("are reported as missing when the letters have no clips", () => {
    expect(new GlossRepairer(["KNOW", "fs-A"]).repair("KNOW BIKE")).toEqual({ glosses: ["KNOW"], missing: ["bike"] });
  });
});
