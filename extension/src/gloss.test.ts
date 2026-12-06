import { describe, expect, it } from "vitest";
import { GlossRepairer, repairSpelling, sourceWords } from "./gloss";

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

describe("fingerspelling checked against the sentence", () => {
  const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ".split("").map((l) => `fs-${l}`);
  const repairer = new GlossRepairer(["PROCESS", "NAME", "THAT", "KNOW", ...letters]);

  it("replaces a garbled spelling with the word it came from", () => {
    expect(repairer.repair("THAT PROCESS NAME fs-INDEFENSE", "That process is called inference.").glosses).toEqual([
      "THAT", "PROCESS", "NAME", "fs-INFERENCE",
    ]);
    const words = sourceWords("Today LLMs power most new chatbots, code assistants and AI agents.");
    expect(repairSpelling("CATHBOWS", words)).toBe("CHATBOTS");
    expect(repairSpelling("TOKEN", sourceWords("from tokenization and GPU batching"))).toBe("TOKENIZATION");
  });

  it("keeps correct spellings and short abbreviations", () => {
    expect(repairSpelling("KERRI", sourceWords("Hi, I'm Kerri."))).toBe("KERRI");
    expect(repairSpelling("TV", sourceWords("Turn on the television."))).toBe("TV");
  });

  it("drops a long spelling that matches nothing in the sentence", () => {
    expect(repairSpelling("VEGETABLE", sourceWords("A model doesn't know how."))).toBeNull();
    const result = repairer.repair("fs-VEGETABLE KNOW", "A model doesn't know how.");
    expect(result.glosses).toEqual(["KNOW"]);
    expect(result.missing).toEqual(["vegetable"]);
  });

  it("checks unknown plain words the same way", () => {
    expect(repairer.repair("KNOW INFRENCE", "They know inference well.").glosses).toEqual(["KNOW", "fs-INFERENCE"]);
  });

  it("leaves spellings alone when no sentence is given", () => {
    expect(repairer.repair("fs-INDEFENSE").glosses).toEqual(["fs-INDEFENSE"]);
  });
});
