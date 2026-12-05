// Extension background worker: keeps one hidden offscreen page alive to run the gloss model.
// The model cannot run here: onnxruntime loads its runtime with import(), which Chrome
// forbids in service workers. An offscreen page is an ordinary page, so it can.

const OFFSCREEN = "offscreen.html";
let creating: Promise<void> | null = null;

async function ensureOffscreen(): Promise<void> {
  if (await chrome.offscreen.hasDocument()) return;
  creating ??= chrome.offscreen
    .createDocument({
      url: OFFSCREEN,
      reasons: [chrome.offscreen.Reason.WORKERS],
      justification: "Runs the on-device English to ASL gloss model.",
    })
    .finally(() => (creating = null));
  await creating;
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (message?.type !== "aslytics-gloss" || !Array.isArray(message.texts)) return false;
  ensureOffscreen()
    .then(() => chrome.runtime.sendMessage({ type: "aslytics-gloss-run", texts: message.texts }))
    .then((reply) => sendResponse(reply ?? { error: "no reply from the gloss model page" }))
    .catch((err) => sendResponse({ error: String(err) }));
  return true; // keep the channel open for the async reply
});
