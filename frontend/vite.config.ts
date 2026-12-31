import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'

// 开发期：浏览器访问 5173，/api 由 Vite 同源转发到后端 8000（SSE 可直接透传）
export default defineConfig({
  plugins: [vue()],
  server: {
    port: 5173,
    proxy: {
      '/api': { target: 'http://127.0.0.1:8000', changeOrigin: true },
    },
  },
})
