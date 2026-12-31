import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  base: '/',
  define: {
    'import.meta.env.VITE_API_BASE_URL': JSON.stringify(process.env.VITE_API_URL ? `https://${process.env.VITE_API_URL}` : ''),
  },
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8001',
    },
  },
})
