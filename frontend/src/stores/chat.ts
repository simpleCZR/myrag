import { ref } from 'vue'
import { defineStore } from 'pinia'
import { ApiError } from '../api/client'
import { approveStream, chatStream } from '../api/chat'
import type { ChatRequest, Citation, Degraded, Interrupt, SessionDetail, SSEFrame } from '../api/types'

export interface ChatMessage {
  key: number; role: 'user' | 'assistant'; content: string
  state: 'streaming' | 'done' | 'error' | 'awaiting'
  turnId: string | null; citations: Citation[]; degraded: Degraded[]; process: SSEFrame[]
  interrupt: Interrupt | null; error: string
}

let seq = 0
function newMsg(role: 'user' | 'assistant', content = ''): ChatMessage {
  seq += 1
  return { key: seq, role, content, state: 'streaming', turnId: null, citations: [], degraded: [], process: [], interrupt: null, error: '' }
}
function isAbort(e: unknown): boolean { return e instanceof Error && e.name === 'AbortError' }
function errText(e: unknown): string { return e instanceof ApiError ? `${e.message}（${e.code}）` : e instanceof Error ? e.message : String(e) }

export const useChat = defineStore('chat', () => {
  const messages = ref<ChatMessage[]>([])
  const sessionId = ref<string | null>(null)
  const kbId = ref<string | null>(null)
  const sending = ref(false)
  const step = ref<{ index: number; max_steps: number } | null>(null)
  let ctrl: AbortController | null = null

  // 累积规则照抄后端 chat.py 的 _merged
  function apply(m: ChatMessage, fr: SSEFrame): boolean {
    switch (fr.event) {
      case 'token': m.content += fr.data.text; return false
      case 'citation': m.citations.push(fr.data); return false
      case 'degraded': m.degraded.push(fr.data); return false
      case 'step': step.value = fr.data; return false
      case 'interrupt': m.interrupt = fr.data; if (fr.data.turn_id) m.turnId = fr.data.turn_id; m.state = 'awaiting'; return true
      case 'turn_end':
        m.turnId = fr.data.turn_id
        if (sessionId.value === null) sessionId.value = fr.data.session_id
        if (typeof fr.data.answer === 'string' && fr.data.answer) m.content = fr.data.answer
        if (fr.data.citations) m.citations = fr.data.citations
        if (fr.data.degraded) m.degraded = fr.data.degraded
        m.state = 'done'
        return true
      case 'error': m.state = 'error'; m.error = `${fr.data.message}（${fr.data.code}）`; return true
      default: m.process.push(fr); return false
    }
  }
  async function run(m: ChatMessage, gen: AsyncGenerator<SSEFrame>) {
    try { for await (const fr of gen) { if (apply(m, fr)) break } }
    finally { if (m.state === 'streaming') m.state = 'done' }
  }
  async function send(text: string) {
    const q = text.trim()
    if (!q || sending.value) return
    const u = newMsg('user', q); const a = newMsg('assistant')
    messages.value.push(u, a); sending.value = true; step.value = null
    ctrl = new AbortController()
    try {
      const req: ChatRequest = { query: q, session_id: sessionId.value, kb_id: kbId.value }
      await run(a, chatStream(req, ctrl.signal))
    } catch (e) { if (!isAbort(e)) { a.state = 'error'; a.error = errText(e) } }
    finally { sending.value = false; ctrl = null }
  }
  async function approve(m: ChatMessage, ok: boolean, comment: string) {
    if (!m.turnId || sending.value) return
    const a = newMsg('assistant')
    messages.value.push(a); sending.value = true
    m.interrupt = null; m.state = 'done'
    ctrl = new AbortController()
    try { await run(a, approveStream(m.turnId, ok, comment, ctrl.signal)) }
    catch (e) { if (!isAbort(e)) { a.state = 'error'; a.error = errText(e) } }
    finally { sending.value = false; ctrl = null }
  }
  function stop() { ctrl?.abort() }
  function reset() { stop(); sessionId.value = null; messages.value = []; step.value = null }
  function load(d: SessionDetail) {
    stop(); sessionId.value = d.id; step.value = null
    messages.value = d.turns.flatMap((t): ChatMessage[] => {
      const u = newMsg('user', t.question); const a = newMsg('assistant', t.answer)
      u.state = 'done'; a.state = 'done'; a.turnId = t.id
      return [u, a]
    })
  }
  return { messages, sessionId, kbId, sending, step, send, approve, stop, reset, load }
})