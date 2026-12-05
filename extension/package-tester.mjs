// Zips the built extension plus the tester guide into aslytics-tester.zip (run after `npm run build`).
import { execFileSync } from "node:child_process";
import { cpSync, existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

if (!existsSync("dist/manifest.json")) throw new Error("Run `npm run build` first");
const stage = mkdtempSync(join(tmpdir(), "aslytics-"));
cpSync("dist", join(stage, "aslytics"), { recursive: true });
cpSync("TESTERS.md", join(stage, "aslytics", "TESTERS.md"));
const out = resolve("aslytics-tester.zip");
rmSync(out, { force: true });
execFileSync("zip", ["-qr", out, "aslytics", "-x", "*.DS_Store"], { cwd: stage });
rmSync(stage, { recursive: true });
console.log(out);
