// Content script: adds the signing overlay to YouTube watch pages.

import { fetchCaptions, visibleCaptionText, watchCaptionRequests, type Caption } from "./captions";
import { exportFeedback, loadFeedback, loadIsSigner, normalizeCorrection, saveFeedback, saveIsSigner, type FeedbackEntry } from "./feedback";
import type { Sequence } from "./landmarks";
import { Lexicon } from "./lexicon";
import { expressionAt } from "./markers";
import { Renderer } from "./renderer";
import { framePosition, Signer, type Signed } from "./signer";
import { DEFAULT_POSITION, DEFAULT_WIDTH, fitPosition, fitSize, loadPosition, loadWidth, savePosition, saveWidth, STEP, type Position } from "./size";


let signer: Signer | null = null;
let session: Session | null = null;

function videoIdFromLocation(): string | null {
  return location.pathname === "/watch" ? new URLSearchParams(location.search).get("v") : null;
}

/** Index of the caption covering time t, or -1. Captions are sorted by start. */
export function captionAt(captions: Caption[], t: number): number {
  let lo = 0, hi = captions.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (captions[mid].start <= t) lo = mid + 1;
    else hi = mid - 1;
  }
  return hi >= 0 && t < captions[hi].end ? hi : -1;
}

/** Index of the first caption that has not finished by time t. */
export function firstCaptionFrom(captions: Caption[], t: number): number {
  let lo = 0, hi = captions.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (captions[mid].end <= t) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

class Session {
  private root = document.createElement("div");
  private status = document.createElement("div");
  private glossLine = document.createElement("div");
  /** The width the tester asked for, and the width that fits right now. */
  private width = DEFAULT_WIDTH;
  private shown = DEFAULT_WIDTH;
  /** Where the tester put the overlay; it is shown as near to that as the window allows. */
  private position: Position = DEFAULT_POSITION;
  private renderer = new Renderer(DEFAULT_WIDTH, fitSize(DEFAULT_WIDTH, window.innerWidth, window.innerHeight).height);
  private onWindowResize = (): void => this.setWidth(this.width, false);
  private captions: Caption[] | null = null;
  private live = { text: "", since: 0 };
  private rest: Sequence | null = null;
  private raf = 0;
  private stopped = false;
  private glossing = false;
  private modelUnavailable = false;
  /** What is being signed right now, so feedback can be attached to it. */
  private current: { english: string; start: number; signed: Signed } | null = null;
  private feedbackNote = document.createElement("span");
  private exportButton = document.createElement("button");

  constructor(private videoId: string, private signerRef: Signer) {
    this.root.id = "aslytics-overlay";
    this.root.style.cssText =
      "position:fixed;z-index:2147483000;" +
      // Solid black: light hands and face read best against it, whatever is on the page behind.
      "background:#000;border:1px solid #333;border-radius:12px;box-shadow:0 4px 18px rgba(0,0,0,.5);" +
      "font:12px/1.4 system-ui,sans-serif;color:#f1f1f1;overflow:hidden";
    const header = document.createElement("div");
    header.style.cssText = "display:flex;justify-content:space-between;align-items:center;padding:6px 10px 6px 20px;background:#1b1d1e;color:#fff;cursor:move;user-select:none;touch-action:none";
    const title = document.createElement("span");
    title.textContent = "ASLytics · experimental";
    title.style.cssText = "flex:1;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
    const headerButton = (label: string, name: string, onclick: () => void): HTMLButtonElement => {
      const b = document.createElement("button");
      b.textContent = label;
      b.title = name;
      b.setAttribute("aria-label", name);
      b.style.cssText = "background:none;border:0;color:#fff;font-size:16px;line-height:1;cursor:pointer;padding:0 5px";
      b.onclick = onclick;
      return b;
    };
    this.makeDraggable(header);
    header.append(
      title,
      headerButton("−", "Make the signer smaller", () => this.setWidth(this.shown - STEP, true)),
      headerButton("+", "Make the signer bigger", () => this.setWidth(this.shown + STEP, true)),
      headerButton("×", "Close ASLytics overlay", () => this.stop()),
    );
    this.glossLine.style.cssText = "padding:4px 10px;min-height:17px;font-weight:600;white-space:nowrap;overflow:hidden;text-overflow:ellipsis";
    this.status.style.cssText = "padding:0 10px 8px;color:#a8a8a8;font-size:11px";
    this.root.append(header, this.renderer.canvas, this.glossLine, this.status, this.buildFeedbackBar(), this.buildResizeGrip());
    this.setWidth(DEFAULT_WIDTH, false);
    document.body.append(this.root);
    this.place(DEFAULT_POSITION, false);
    loadWidth().then((width) => !this.stopped && this.setWidth(width, false), () => undefined);
    loadPosition().then((position) => !this.stopped && this.place(position, false), () => undefined);
    window.addEventListener("resize", this.onWindowResize);
    void this.start();
  }

  /** Resize the overlay to the nearest width that fits the window; `remember` keeps it for next time. */
  private setWidth(wanted: number, remember: boolean): void {
    const { width, height } = fitSize(wanted, window.innerWidth, window.innerHeight);
    // Without `remember` the wanted width is kept, so a window that grows back gives the size back.
    this.width = remember ? width : wanted;
    this.shown = width;
    this.root.style.width = `${width}px`;
    this.renderer.resize(width, height);
    if (this.rest) this.renderer.draw(this.rest, this.rest.n - 1);
    if (remember) void saveWidth(width).catch(() => undefined);
    this.place(this.position, false);
  }

  /** Put the overlay as near to the wanted place as fits in the window; `remember` keeps it for next time. */
  private place(wanted: Position, remember: boolean): void {
    const panel = { width: this.root.offsetWidth, height: this.root.offsetHeight };
    const fitted = fitPosition(wanted, panel, window.innerWidth, window.innerHeight);
    this.position = remember ? fitted : wanted;
    this.root.style.right = `${fitted.right}px`;
    this.root.style.bottom = `${fitted.bottom}px`;
    if (remember) void savePosition(fitted).catch(() => undefined);
  }

  /** Dragging the top bar moves the overlay. */
  private makeDraggable(bar: HTMLElement): void {
    bar.title = "Drag to move";
    let from: { x: number; y: number; right: number; bottom: number } | null = null;
    bar.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || (e.target as HTMLElement).closest("button")) return;
      from = { x: e.clientX, y: e.clientY, right: parseFloat(this.root.style.right), bottom: parseFloat(this.root.style.bottom) };
      bar.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    bar.addEventListener("pointermove", (e) => {
      if (from) this.place({ right: from.right - (e.clientX - from.x), bottom: from.bottom - (e.clientY - from.y) }, false);
    });
    const end = (): void => {
      if (!from) return;
      from = null;
      this.place(this.position, true);
    };
    bar.addEventListener("pointerup", end);
    bar.addEventListener("pointercancel", end);
  }

  /** Corner handle: the overlay sits bottom-right, so dragging its top-left corner outward grows it. */
  private buildResizeGrip(): HTMLElement {
    const grip = document.createElement("div");
    grip.title = "Drag to resize";
    grip.style.cssText =
      "position:absolute;left:0;top:0;width:16px;height:16px;cursor:nwse-resize;touch-action:none;" +
      "background:linear-gradient(135deg,#8a8a8a 0 4px,transparent 4px 6px,#8a8a8a 6px 8px,transparent 8px)";
    let from: { x: number; width: number } | null = null;
    grip.addEventListener("pointerdown", (e) => {
      from = { x: e.clientX, width: this.shown };
      grip.setPointerCapture(e.pointerId);
      e.preventDefault();
    });
    grip.addEventListener("pointermove", (e) => {
      if (from) this.setWidth(from.width + (from.x - e.clientX), false);
    });
    const end = (): void => {
      if (!from) return;
      from = null;
      this.setWidth(this.width, true);
    };
    grip.addEventListener("pointerup", end);
    grip.addEventListener("pointercancel", end);
    return grip;
  }

  private async start(): Promise<void> {
    this.status.textContent = "Loading captions…";
    try {
      this.captions = await fetchCaptions(this.videoId, () => this.stopped);
      this.status.textContent = "Word-by-word signs, not full ASL";
    } catch (err) {
      this.status.textContent = `${(err as Error).message}. Turn on captions (CC) to sign what is shown.`;
    }
    if (!this.stopped) this.raf = requestAnimationFrame(this.tick);
  }

  private tick = (): void => {
    if (this.stopped) return;
    this.raf = requestAnimationFrame(this.tick);
    const video = document.querySelector<HTMLVideoElement>("video.html5-main-video");
    if (!video) return;

    let signed: Signed | null = null;
    let elapsed = 0, duration = 1;
    if (this.captions) {
      const i = captionAt(this.captions, video.currentTime);
      this.glossAhead(firstCaptionFrom(this.captions, video.currentTime));
      if (i >= 0) {
        const caption = this.captions[i];
        signed = this.signerRef.sign(caption.text);
        elapsed = video.currentTime - caption.start;
        duration = caption.end - caption.start;
      }
    } else {
      // Fallback: sign whatever caption text the player is showing right now.
      const text = visibleCaptionText();
      if (text !== this.live.text) this.live = { text, since: video.currentTime };
      if (text) {
        signed = this.signerRef.sign(text);
        elapsed = Math.max(0, video.currentTime - this.live.since);
        duration = 3;
      }
    }

    if (signed?.sequence) {
      const shown = this.captions ? this.captions[captionAt(this.captions, video.currentTime)] : { text: this.live.text, start: this.live.since };
      this.current = { english: shown.text, start: shown.start, signed };
      this.rest = signed.sequence;
      this.glossLine.textContent = signed.glosses.join(" ");
      if (this.captions) {
        this.status.textContent =
          signed.source === "model" ? "Gloss model · experimental, unreviewed" : "Word-by-word signs, not full ASL";
      }
      const position = framePosition(signed.sequence, elapsed, duration);
      this.renderer.draw(signed.sequence, position, expressionAt(signed.markers, position, signed.sequence.n));
    } else {
      this.glossLine.textContent = "";
      // Between captions, hold the end of the last sign rather than vanish.
      if (this.rest) this.renderer.draw(this.rest, this.rest.n - 1);
    }
  };

  /** Ask the background worker to gloss the next few captions, a small batch at a time. */
  private glossAhead(from: number): void {
    if (this.glossing || this.modelUnavailable || !this.captions) return;
    const batch: string[] = [];
    for (let i = from; i < this.captions.length && i < from + 12 && batch.length < 4; i++) {
      const text = this.captions[i].text;
      if (!this.signerRef.hasModelGloss(text) && !batch.includes(text)) batch.push(text);
    }
    if (batch.length === 0) return;
    this.glossing = true;
    chrome.runtime.sendMessage({ type: "aslytics-gloss", texts: batch }, (reply?: { glosses?: string[]; error?: string }) => {
      this.glossing = false;
      if (chrome.runtime.lastError || !reply?.glosses) {
        // Keep working with the word-by-word fallback rather than retrying every frame.
        this.modelUnavailable = true;
        console.warn("[ASLytics] gloss model unavailable:", chrome.runtime.lastError?.message ?? reply?.error);
        return;
      }
      batch.forEach((text, k) => this.signerRef.setModelGloss(text, reply.glosses![k] ?? ""));
    });
  }

  /** Thumbs up / down, an optional correction, and export of everything collected so far. */
  private buildFeedbackBar(): HTMLElement {
    const bar = document.createElement("div");
    bar.style.cssText = "padding:6px 10px 8px;border-top:1px solid #333";
    const row = document.createElement("div");
    row.style.cssText = "display:flex;align-items:center;gap:6px";
    const buttonCss = "border:1px solid #4a4a4a;border-radius:6px;background:#1c1c1c;color:#f1f1f1;cursor:pointer;font-size:12px;padding:2px 7px";
    const button = (label: string, title: string): HTMLButtonElement => {
      const b = document.createElement("button");
      b.textContent = label;
      b.title = title;
      b.setAttribute("aria-label", title);
      b.style.cssText = buttonCss;
      return b;
    };
    const up = button("👍", "This signing looks right");
    const down = button("👎", "This signing looks wrong");
    this.feedbackNote.style.cssText = "flex:1;color:#a8a8a8;font-size:11px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap";
    this.exportButton.style.cssText = buttonCss;
    this.exportButton.title = "Save your feedback as a file";
    row.append(up, down, this.feedbackNote, this.exportButton);

    const form = document.createElement("div");
    form.style.cssText = "display:none;margin-top:6px";
    const english = document.createElement("div");
    english.style.cssText = "color:#c8c8c8;font-size:11px;margin-bottom:4px";
    const input = document.createElement("input");
    input.placeholder = "Correct gloss, e.g. BATHROOM WHERE (optional)";
    input.setAttribute("aria-label", "Correct gloss");
    input.style.cssText = "width:100%;box-sizing:border-box;font:12px system-ui,sans-serif;padding:4px 6px;border:1px solid #4a4a4a;border-radius:6px;background:#1c1c1c;color:#f1f1f1";
    const save = button("Save", "Save this feedback");
    save.style.marginTop = "4px";
    form.append(english, input, save);
    // Keep typing away from YouTube's keyboard shortcuts (space, k, f, ...).
    for (const type of ["keydown", "keyup", "keypress"] as const) input.addEventListener(type, (e) => e.stopPropagation());

    // Ratings from people who do not sign are kept but not used to train the model.
    const signerLabel = document.createElement("label");
    signerLabel.style.cssText = "display:flex;align-items:center;gap:5px;margin-top:6px;color:#c8c8c8;font-size:11px;cursor:pointer";
    const signerBox = document.createElement("input");
    signerBox.type = "checkbox";
    signerBox.style.margin = "0";
    signerLabel.append(signerBox, "I sign ASL");
    loadIsSigner().then((value) => (signerBox.checked = value), () => undefined);
    signerBox.onchange = () => void saveIsSigner(signerBox.checked).catch(() => undefined);

    let pending: Omit<FeedbackEntry, "rating" | "correction"> | null = null;
    let resume = false;
    const snapshot = (): Omit<FeedbackEntry, "rating" | "correction"> | null => {
      const video = document.querySelector<HTMLVideoElement>("video.html5-main-video");
      if (!this.current || !this.current.english) return null;
      return {
        at: new Date().toISOString(),
        videoId: this.videoId,
        time: Math.round((video?.currentTime ?? 0) * 10) / 10,
        captionStart: Math.round(this.current.start * 10) / 10,
        english: this.current.english,
        gloss: this.current.signed.glosses.join(" "),
        source: this.current.signed.source,
        signer: signerBox.checked,
      };
    };
    const record = (entry: FeedbackEntry): void => {
      saveFeedback(entry).then(
        (count) => this.showFeedbackCount(count, "Saved"),
        () => (this.feedbackNote.textContent = "Could not save"),
      );
    };
    up.onclick = () => {
      const base = snapshot();
      if (!base) return void (this.feedbackNote.textContent = "Nothing signed yet");
      form.style.display = "none";
      record({ ...base, rating: "up" });
    };
    down.onclick = () => {
      pending = snapshot();
      if (!pending) return void (this.feedbackNote.textContent = "Nothing signed yet");
      english.textContent = `"${pending.english}" → ${pending.gloss}`;
      // Hold the video on this caption while the tester writes, so the correction is about what they see.
      const video = document.querySelector<HTMLVideoElement>("video.html5-main-video");
      resume = !!video && !video.paused;
      if (resume) video!.pause();
      input.value = "";
      form.style.display = "block";
      input.focus();
    };
    const submit = (): void => {
      if (!pending) return;
      const correction = normalizeCorrection(input.value);
      record({ ...pending, rating: "down", ...(correction ? { correction } : {}) });
      pending = null;
      form.style.display = "none";
      if (resume) void document.querySelector<HTMLVideoElement>("video.html5-main-video")?.play();
      resume = false;
    };
    save.onclick = submit;
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") submit();
    });
    this.exportButton.onclick = () => {
      exportFeedback().then(
        (count) => (this.feedbackNote.textContent = count ? `Exported ${count}` : "No feedback yet"),
        () => (this.feedbackNote.textContent = "Could not export"),
      );
    };
    loadFeedback().then((all) => this.showFeedbackCount(all.length, ""), () => this.showFeedbackCount(0, ""));
    bar.append(row, form, signerLabel);
    return bar;
  }

  private showFeedbackCount(count: number, note: string): void {
    this.feedbackNote.textContent = note;
    this.exportButton.textContent = `Export (${count})`;
  }

  stop(): void {
    this.stopped = true;
    cancelAnimationFrame(this.raf);
    window.removeEventListener("resize", this.onWindowResize);
    this.renderer.dispose();
    this.root.remove();
  }
}

async function onNavigate(): Promise<void> {
  session?.stop();
  session = null;
  const videoId = videoIdFromLocation();
  if (!videoId) return;
  try {
    signer ??= new Signer(await Lexicon.load(chrome.runtime.getURL("lexicon/")));
  } catch (err) {
    console.warn("[ASLytics]", err);
    return;
  }
  if (videoIdFromLocation() === videoId) session = new Session(videoId, signer);
}

if (typeof chrome !== "undefined" && chrome.runtime?.id) {
  watchCaptionRequests();
  // YouTube is a single-page app: this event fires on every in-site navigation.
  document.addEventListener("yt-navigate-finish", () => void onNavigate());
  void onNavigate();
}
