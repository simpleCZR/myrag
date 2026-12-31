import type { ApiResponse, Refreshed, SSEFrame } from './types'

const KEY_A = 'myrag.access'
const KEY_R = 'myrag.refresh'
export const LOGOUT_EVENT = 'myrag:logout'

export class ApiError extends Error {
  status: number
  code: number
  data: unknown
  constructor(status: number, code: number, message: string, data: unknown = null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.data = data
  }
}

export const tokens = {
  get access(): string | null { return sessionStorage.getItem(KEY_A) },
  set access(v: string | null) { if (v) sessionStorage.setItem(KEY_A, v); else sessionStorage.removeItem(KEY_A) },
  get refresh(): string | null { return sessionStorage.getItem(KEY_R) },
  set refresh(v: string | null) { if (v) sessionStorage.setItem(KEY_R, v); else sessionStorage.removeItem(KEY_R) },
}
export function clearTokens(): void { tokens.access = null; tokens.refresh = null }

async function refreshAccess(): Promise<boolean> {
  const r = tokens.refresh
  if (!r) return false
  try {
    const res = await fetch('/api/v1/auth/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ refresh_token: r }) })
    const body = (await res.json().catch(() => null)) as ApiResponse<Refreshed> | null
    if (!res.ok || !body || body.code !== 0 || !body.data) return false
    tokens.access = body.data.access_token
    return true
  } catch { return false }
}

interface Opts { auth?: boolean; retry?: boolean }

export async function request<T>(path: string, init: RequestInit = {}, opts: Opts = {}): Promise<T> {
  const auth = opts.auth !== false
  const headers = new Headers(init.headers)
  if (auth && tokens.access) headers.set('Authorization', `Bearer ${tokens.access}`)
  if (init.body !== undefined && !headers.has('Content-Type')) headers.set('Content-Type', 'application/json')
  const res = await fetch(path, { ...init, headers })
  const body = (await res.json().catch(() => null)) as ApiResponse<T> | null
  if (res.ok && body && body.code === 0) return body.data
  if (auth && res.status === 401 && !opts.retry && tokens.refresh) {
    if (await refreshAccess()) return request<T>(path, init, { ...opts, retry: true })
    clearTokens()
    window.dispatchEvent(new Event(LOGOUT_EVENT))
  }
  throw new ApiError(res.status, body?.code ?? 50000, body?.message ?? res.statusText, body?.data ?? null)
}

export async function openStream(path: string, body: unknown, signal: AbortSignal): Promise<Response> {
  if (!tokens.access) throw new ApiError(401, 40101, '未登录')
  const doFetch = () => fetch(path, { method: 'POST', headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${tokens.access ?? ''}` }, body: JSON.stringify(body), signal })
  let res = await doFetch()
  if (res.status === 401 && tokens.refresh && (await refreshAccess())) res = await doFetch()
  if (!res.ok) {
    const err = (await res.json().catch(() => null)) as ApiResponse<unknown> | null
    throw new ApiError(res.status, err?.code ?? 50000, err?.message ?? res.statusText, err?.data ?? null)
  }
  return res
}

export async function* sseFrames(res: Response): AsyncGenerator<SSEFrame> {
  if (!res.body) throw new ApiError(500, 50000, '无响应体')
  const reader = res.body.getReader()
  const dec = new TextDecoder('utf-8')
  let buf = ''
  try {
    for (;;) {
      const { value, done } = await reader.read()
      if (done || !value) break
      buf += dec.decode(value, { stream: true })
      let i = buf.indexOf('\n\n')
      while (i >= 0) { yield parseFrame(buf.slice(0, i)); buf = buf.slice(i + 2); i = buf.indexOf('\n\n') }
    }
    if (buf.trim()) yield parseFrame(buf)
  } finally { reader.releaseLock() }
}

function parseFrame(raw: string): SSEFrame {
  let event = 'message'
  let data = ''
  for (const line of raw.split('\n')) {
    if (line.startsWith('event:')) event = line.slice(6).trim()
    else if (line.startsWith('data:')) data += line.slice(5).replace(/^ /, '')
  }
  let parsed: unknown
  try { parsed = JSON.parse(data) } catch { parsed = data }
  return { event, data: parsed } as SSEFrame
}

export function asList<T>(d: unknown): T[] {
  if (Array.isArray(d)) return d as T[]
  if (d && typeof d === 'object' && Array.isArray((d as { items?: unknown }).items)) return (d as { items: T[] }).items
  return []
}