import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/vision-api': {
        target: 'http://127.0.0.1:8200',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/vision-api/, ''),
      },
      '/control-api': {
        target: 'http://127.0.0.1:4100',
        changeOrigin: true,
        rewrite: (p) => p.replace(/^\/control-api/, ''),
      },
    },
  },
});
