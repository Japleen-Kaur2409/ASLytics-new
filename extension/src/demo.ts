// Development page: type text, watch it signed on a loop. Not part of the extension build.

import { FPS } from "./landmarks";
import { Lexicon } from "./lexicon";
import { expressionAt } from "./markers";
import { Renderer } from "./renderer";
import { loadGlossModel, type Glosser } from "./glossModel";
import { Signer, type Signed } from "./signer";
import { fitSize } from "./size";

const input = document.querySelector<HTMLInputElement>("#text")!;
const info = document.querySelector<HTMLDivElement>("#info")!;
const renderer = new Renderer(320, 400);
document.querySelector("#stage")!.append(renderer.canvas);

const lexicon = await Lexicon.load("/lexicon/");
const signer = new Signer(lexicon);
const params = new URLSearchParams(location.search);
// ?text=... presets the box. Text starting "gloss:" is taken as gloss directly, e.g. "gloss: MY NAME fs-SAM".
if (params.get("text")) input.value = params.get("text")!;
// ?width=... tries another overlay size, the same way the extension's resize controls do.
if (params.get("width")) {
  const size = fitSize(Number(params.get("width")), window.innerWidth, window.innerHeight);
  document.querySelector<HTMLElement>("#stage")!.style.width = `${size.width}px`;
  renderer.resize(size.width, size.height);
}
const RAW = /^gloss:\s*/i;
let current: Signed = signer.sign(input.value);
let startedAt = performance.now();

let glosser: Glosser | null = null;
let modelNote = "loading gloss model…";

function update(): void {
  const text = input.value;
  if (RAW.test(text)) signer.setModelGloss(text, text.replace(RAW, ""));
  current = signer.sign(text);
  startedAt = performance.now();
  if (glosser && !signer.hasModelGloss(text)) {
    const began = performance.now();
    void glosser([text]).then(([raw]) => {
      signer.setModelGloss(text, raw);
      modelNote = `model wrote "${raw}" in ${Math.round(performance.now() - began)} ms`;
      if (input.value === text) update();
    });
  }
  const seconds = current.sequence ? (current.sequence.n / FPS).toFixed(1) : "0";
  info.textContent =
    `${lexicon.glosses.length} signs in the dictionary. [${current.source}] Signing: ${current.glosses.join(" ") || "(nothing)"} (${seconds}s). ${modelNote}` +
    (current.missing.length ? `. Not in the dictionary: ${current.missing.join(", ")}` : "");
}
input.addEventListener("change", update);
update();
loadGlossModel("/models/", "/ort/")
  .then((g) => {
    glosser = g;
    modelNote = "gloss model ready";
    update();
  })
  .catch((err) => {
    modelNote = `gloss model failed: ${err}`;
    update();
  });

// Lets automated checks freeze the animation at an exact frame.
const frozen = params.get("frame");

function tick(): void {
  requestAnimationFrame(tick);
  if (!current.sequence) return;
  const seq = current.sequence;
  const loop = seq.n / FPS + 0.8; // pause briefly on the last frame, then repeat
  const elapsed = ((performance.now() - startedAt) / 1000) % loop;
  const position = frozen !== null ? Number(frozen) : Math.min(seq.n - 1, elapsed * FPS);
  renderer.draw(seq, position, expressionAt(current.markers, position, seq.n));
}
tick();
