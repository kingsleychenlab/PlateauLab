import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The frontend is a thin client: every geometry/metric comes from the FastAPI
// backend. In dev we proxy /api to the uvicorn server on :8000.
export default defineConfig({
  plugins: [react()],
  server: {
    proxy: {
      "/api": "http://localhost:8000",
    },
  },
});
