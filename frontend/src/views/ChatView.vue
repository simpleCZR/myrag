<script setup lang="ts">
import { nextTick, onMounted, ref } from 'vue'
import { useRouter } from 'vue-router'
import { useAuth } from '../stores/auth'
import { useChat, type ChatMessage } from '../stores/chat'
import { getSession, listSessions, sendFeedback } from '../api/chat'
import { listKbs } from '../api/kb'
import { ApiError } from '../api/client'
import type { KbItem, SessionSummary } from '../api/types'

const auth = useAuth()
const chat = useChat()
const router = useRouter()
const draft = ref('')
const sessions = ref<SessionSummary[]>([])
const kbs = ref<KbItem[]>([])
const sideError = ref('')
const comment = ref<Record<number, string>>({})
const feedbackDone = ref(new Set<number>())
const listEl = ref<HTMLElement | null>(null)

function txt(e: unknown): string { return e instanceof ApiError ? `${e.message}（${e.code}）` : e instanceof Error ? e.message : String(e) }
async function scrollBottom() { await nextTick(); listEl.value?.scrollTo({ top: listEl.value.scrollHeight }) }
async function submit() {
  const t = draft.value
  if (!t.trim() || chat.sending) return
  draft.value = ''
  await chat.send(t)
  await scrollBottom()
}
function onKey(e: KeyboardEvent) {
  if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); void submit() }
}
async function openSession(s: SessionSummary) {
  try { chat.load(await getSession(s.id)); await scrollBottom() } catch (e) { sideError.value = txt(e) }
}
async function thumb(m: ChatMessage, rating: 'up' | 'down') {
  if (!m.turnId) return
  try { await sendFeedback(m.turnId, rating, comment.value[m.key] ?? ''); feedbackDone.value.add(m.key) } catch (e) { m.error = txt(e) }
}
onMounted(async () => {
  const [s, k] = await Promise.allSettled([listSessions(), listKbs()])
  if (s.status === 'fulfilled') sessions.value = s.value
  if (k.status === 'fulfilled') kbs.value = k.value
  if (s.status === 'rejected') sideError.value = txt(s.reason)
})
</script>

<template>
  <div class="shell">
    <aside>
      <div class="brand">myrag</div>
      <button class="new" :disabled="chat.sending" @click="chat.reset()">＋ 新对话</button>
      <label class="kb">知识库
        <select v-model="chat.kbId">
          <option :value="null">不检索（纯聊天）</option>
          <option v-for="k in kbs" :key="k.id" :value="k.id">{{ k.name }}</option>
        </select>
      </label>
      <ul class="sessions">
        <li v-for="s in sessions" :key="s.id" :class="{ active: s.id === chat.sessionId }" :title="s.title" @click="openSession(s)">{{ s.title }}</li>
      </ul>
      <div class="me">
        <span>{{ auth.user?.username ?? '' }}（{{ auth.user?.role ?? '' }}）</span>
        <button @click="auth.logout(); router.push('/login')">退出</button>
      </div>
    </aside>
    <main>
      <header>
        <span>会话 {{ chat.sessionId ?? '（新）' }}</span>
        <span v-if="chat.step">第 {{ chat.step.index }}/{{ chat.step.max_steps }} 步</span>
      </header>
      <p v-if="sideError" class="error">{{ sideError }}</p>
      <div ref="listEl" class="msgs">
        <div v-for="m in chat.messages" :key="m.key" class="msg" :class="m.role">
          <div class="who">{{ m.role === 'user' ? '你' : '助手' }}</div>
          <div class="body">
            <div class="text">{{ m.content }}<span v-if="m.state === 'streaming'" class="cursor">▍</span></div>
            <details v-if="m.process.length"><summary>过程（{{ m.process.length }}）</summary><pre>{{ JSON.stringify(m.process, null, 1) }}</pre></details>
            <details v-if="m.citations.length" class="cites"><summary>引用 {{ m.citations.length }}</summary><pre>{{ JSON.stringify(m.citations, null, 1) }}</pre></details>
            <p v-for="(d, i) in m.degraded" :key="i" class="degraded">降级：{{ d.reason }} → {{ d.fallback }}</p>
            <div v-if="m.interrupt" class="interrupt">
              <p>工具 <b>{{ m.interrupt.name }}</b> 等待审批（{{ m.interrupt.reason }}<template v-if="m.interrupt.expires_at">，有效至 {{ m.interrupt.expires_at }}</template>）</p>
              <pre>{{ JSON.stringify(m.interrupt.args_masked, null, 1) }}</pre>
              <template v-if="m.turnId">
                <input v-model="comment[m.key]" placeholder="备注（可选，≤500）" maxlength="500" />
                <button :disabled="chat.sending" @click="chat.approve(m, true, comment[m.key] ?? '')">批准</button>
                <button :disabled="chat.sending" @click="chat.approve(m, false, comment[m.key] ?? '')">拒绝</button>
              </template>
              <span v-else class="error">（事件未带 turn_id，无法在此审批）</span>
            </div>
            <p v-if="m.error" class="error">{{ m.error }}</p>
            <div v-if="m.role === 'assistant' && m.state === 'done' && m.turnId" class="fb">
              <input v-model="comment[m.key]" placeholder="反馈备注（可选）" maxlength="500" />
              <template v-if="!feedbackDone.has(m.key)">
                <button @click="thumb(m, 'up')">👍</button>
                <button @click="thumb(m, 'down')">👎</button>
              </template>
              <span v-else>已反馈</span>
            </div>
          </div>
        </div>
      </div>
      <footer>
        <textarea v-model="draft" maxlength="4000" placeholder="输入问题（Enter 发送，Shift+Enter 换行，≤4000 字）" @keydown="onKey" />
        <button v-if="!chat.sending" class="send" :disabled="!draft.trim()" @click="submit">发送</button>
        <button v-else class="stop" @click="chat.stop()">停止</button>
      </footer>
    </main>
  </div>
</template>

<style scoped>
.shell { display: grid; grid-template-columns: 240px 1fr; height: 100%; }
aside { display: flex; flex-direction: column; gap: 8px; padding: 12px; border-right: 1px solid var(--line); background: var(--card); }
.brand { font-weight: 700; font-size: 18px; }
.kb { display: grid; gap: 4px; font-size: 12px; }
.sessions { list-style: none; margin: 0; padding: 0; flex: 1; overflow: auto; }
.sessions li { padding: 6px 8px; border-radius: 6px; cursor: pointer; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sessions li.active, .sessions li:hover { background: var(--bg); }
.me { display: flex; justify-content: space-between; align-items: center; font-size: 12px; }
main { display: flex; flex-direction: column; min-height: 0; }
header { display: flex; justify-content: space-between; padding: 8px 16px; font-size: 12px; color: #888; border-bottom: 1px solid var(--line); }
.msgs { flex: 1; overflow: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
.msg { display: flex; gap: 8px; }
.msg .who { width: 36px; font-size: 12px; color: #888; padding-top: 4px; }
.msg .body { flex: 1; min-width: 0; background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 8px 12px; }
.msg.user .body { background: transparent; border-color: transparent; white-space: pre-wrap; }
.text { white-space: pre-wrap; word-break: break-word; }
.cursor { color: var(--accent, #2f6feb); }
.degraded { font-size: 12px; color: #a60; margin: 4px 0; }
.interrupt { border: 1px solid #c9a227; border-radius: 6px; padding: 8px; margin: 6px 0; display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
.interrupt pre, details pre { flex-basis: 100%; }
.fb { display: flex; gap: 6px; align-items: center; margin-top: 6px; font-size: 12px; }
footer { display: flex; gap: 8px; padding: 12px 16px; border-top: 1px solid var(--line); }
textarea { flex: 1; height: 72px; resize: vertical; }
.send { background: var(--accent, #2f6feb); color: #fff; border-color: transparent; }
</style>