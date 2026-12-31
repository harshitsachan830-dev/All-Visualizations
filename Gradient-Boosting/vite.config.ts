import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  base: '/',
  define: {
    'import.meta.env.VITE_API_BASE_URL': JSON.stringify(process.env.VITE_API_BASE_URL || (process.env.RENDER ? 'https://gradient-boosting-f8zw.onrender.com' : '')),
  },
  server: {
    proxy: {
      '/api': 'http://127.0.0.1:8001',
    },
  },
})
