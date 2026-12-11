import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// VITE_API_URL (default http://localhost:8000) points at the FastAPI backend.
// On Firebase Hosting (backend offline) the app silently falls back to the
// cached demo snapshot in src/data/fallbackData.ts — see src/lib/api.ts.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
  },
  build: {
    outDir: 'dist',
    sourcemap: false,
  },
});
