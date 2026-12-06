# ASLytics tester guide

Thanks for trying ASLytics. It is an early research prototype that signs YouTube
captions with a stick-figure avatar. It makes mistakes, no fluent signer has reviewed
its output yet, and it is not a substitute for a human interpreter.

## Please read first: the sign data is research-only

The signs in this build are derived from the ASL Citizen dataset, which Microsoft
releases for non-commercial research use only. You are receiving this as a research
collaborator. Please:

- use it only to evaluate and improve ASLytics;
- do not pass this folder or zip on to anyone else, and do not post it online;
- delete it when you are done testing.

## Install (Chrome, about two minutes)

1. Unzip `aslytics-tester.zip`. You get a folder called `aslytics`.
2. In Chrome, open `chrome://extensions`.
3. Turn on **Developer mode** (top right).
4. Click **Load unpacked** (top left) and choose the `aslytics` folder.
5. A card named **ASLytics (experimental)** appears. Leave its switch on.

To update to a newer build: replace the folder with the new one, then click the
circular arrow on the ASLytics card.

## Use it

Open any YouTube video that has English captions. A small panel appears at the bottom
right with the avatar, the signs being shown (in capitals), and a status line:

- **Gloss model · experimental, unreviewed** — the trained model chose the signs and their order.
- **Word-by-word signs, not full ASL** — a simple fallback, shown briefly while the model starts.

It works best on slow, plainly spoken videos. Fast or technical speech comes out badly.

To make the panel bigger or smaller, press **+** or **−** in its top bar, or drag the
striped corner at its top left. To move it, drag its top bar. It remembers the size and
place you chose.

## Give feedback

Under the avatar:

- **I sign ASL** — tick this once if you sign ASL. Only feedback from signers is used
  to train the model; everyone else's is still read for bugs and timing problems.
- **👍** the signing for this caption looks right.
- **👎** it looks wrong. The video pauses and a box opens showing the English and the signs. If you know ASL
  gloss, type what it should have been (for example `BATHROOM WHERE`; write
  fingerspelled words as `fs-KERRI`) and press **Save**. You can also press Save with
  the box empty.
- **Export (n)** saves everything you have rated as a file named
  `aslytics-feedback-<date>.jsonl` in your Downloads folder. Send that file back.

Corrections from people who sign ASL are what improve the model. If you do not sign,
👍/👎 and notes about bugs or timing are still useful.

## What is stored

Each rating stores the YouTube video ID, the time in the video, the caption text, the
signs shown, your rating, your correction and whether "I sign ASL" was ticked. It stays in your browser until you press
Export. Nothing is uploaded, and the extension makes no network requests of its own.
Removing the extension deletes the stored feedback.
