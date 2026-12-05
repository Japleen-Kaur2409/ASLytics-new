import { defineConfig } from "vite";

// Second build: the background service worker and the offscreen model page, as ES modules next to content.js.
export default defineConfig({
  publicDir: false,
  build: {
    outDir: "dist",
    emptyOutDir: false,
    lib: {
      entry: { background: "src/background.ts", offscreen: "src/offscreen.ts" },
      formats: ["es"],
      fileName: (_format, name) => `${name}.js`,
    },
  },
});
