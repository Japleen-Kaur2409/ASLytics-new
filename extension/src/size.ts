// Size and place of the signing overlay. The tester picks a width (the figure keeps a 4:5
// shape) and can drag the overlay anywhere in the window.

export const DEFAULT_WIDTH = 320;
export const MIN_WIDTH = 200;
export const MAX_WIDTH = 720;
export const STEP = 60;

const KEY = "aslytics-width";
// Room the overlay needs besides the figure: its own text and buttons, and the gap under it.
const CHROME_HEIGHT = 300;
const SIDE_MARGIN = 48;

export interface Size {
  width: number;
  height: number;
}

/** The nearest size to the wanted width that still fits in the window. */
export function fitSize(wanted: number, windowWidth: number, windowHeight: number): Size {
  const room = Math.max(140, windowHeight - CHROME_HEIGHT);
  const widest = Math.max(MIN_WIDTH, Math.min(MAX_WIDTH, windowWidth - SIDE_MARGIN, room * 0.8));
  const width = Math.round(Math.max(MIN_WIDTH, Math.min(widest, Number.isFinite(wanted) ? wanted : DEFAULT_WIDTH)));
  // On short windows the figure gets squatter rather than running off the top.
  return { width, height: Math.round(Math.min(width * 1.25, room)) };
}

export async function loadWidth(): Promise<number> {
  const value = (await chrome.storage.local.get(KEY))[KEY];
  return typeof value === "number" && Number.isFinite(value) ? value : DEFAULT_WIDTH;
}

export async function saveWidth(width: number): Promise<void> {
  await chrome.storage.local.set({ [KEY]: width });
}

/** Where the overlay sits, as the gaps from the window's right and bottom edges. */
export interface Position {
  right: number;
  bottom: number;
}

export const DEFAULT_POSITION: Position = { right: 24, bottom: 96 };
const POSITION_KEY = "aslytics-position";

/** The nearest position that keeps the whole overlay inside the window. */
export function fitPosition(wanted: Position, panel: Size, windowWidth: number, windowHeight: number): Position {
  const clamp = (value: number, most: number): number =>
    Math.round(Math.max(0, Math.min(most, Number.isFinite(value) ? value : 0)));
  return {
    right: clamp(wanted.right, windowWidth - panel.width),
    bottom: clamp(wanted.bottom, windowHeight - panel.height),
  };
}

export async function loadPosition(): Promise<Position> {
  const value = (await chrome.storage.local.get(POSITION_KEY))[POSITION_KEY] as Partial<Position> | undefined;
  return typeof value?.right === "number" && typeof value?.bottom === "number"
    ? { right: value.right, bottom: value.bottom }
    : DEFAULT_POSITION;
}

export async function savePosition(position: Position): Promise<void> {
  await chrome.storage.local.set({ [POSITION_KEY]: position });
}
