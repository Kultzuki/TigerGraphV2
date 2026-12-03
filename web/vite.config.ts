import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// In development the live agent (./serve.sh) answers /api on :8710. The data under public/ is
// served by Vite in development and by scripts/serve_web.py in production, so the build does not
// copy it (`bun run build:static` does, for hosting without the agent).
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { port: 5173, proxy: { "/api": "http://127.0.0.1:8710" } },
  build: { outDir: "dist", copyPublicDir: false, sourcemap: false, chunkSizeWarningLimit: 900 },
});
