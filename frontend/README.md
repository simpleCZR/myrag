# myrag frontend
Vue 3 + TypeScript + Vite；vue-router、pinia。后端契约见 `src/api/types.ts`（逐字对齐 auth.py / chat.py / sessions.py / kb.py / translator.py）。
- 开发：`npm install` → `npm run dev`（http://localhost:5173；`/api` 代理到 127.0.0.1:8000，后端需先启动）
- 构建：`npm run build`（vue-tsc -b + vite build → dist/，已忽略）
- 登录：POST /api/v1/auth/login 换 Bearer 双令牌（存 sessionStorage）；401 时自动用 refresh_token 换一次 access，失败回登录页
- 问答：POST /api/v1/chat（SSE，fetch 流解析，`event:`/`data:` 帧）；工具审批走 POST /api/v1/chat/{turn_id}/approve 的第二条流