import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import tailwindcss from '@tailwindcss/vite'

// Dev: /api is proxied to the FastAPI backend. Production: set VITE_API_BASE_URL at build time (Vercel env var).
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173, proxy: { '/api': process.env.VITE_PROXY_TARGET || 'http://127.0.0.1:8000' } },
})
