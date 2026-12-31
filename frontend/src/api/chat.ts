import { asList, openStream, request, sseFrames } from './client'
import type { ChatRequest, SessionDetail, SessionSummary, SSEFrame } from './types'

export async function* chatStream(req: ChatRequest, signal: AbortSignal): AsyncGenerator<SSEFrame> {
  yield* sseFrames(await openStream('/api/v1/chat', req, signal))
}
export async function* approveStream(turnId: string, approve: boolean, comment: string, signal: AbortSignal): AsyncGenerator<SSEFrame> {
  yield* sseFrames(await openStream(`/api/v1/chat/${turnId}/approve`, { approve, comment }, signal))
}
export function sendFeedback(turnId: string, rating: 'up' | 'down', comment = ''): Promise<{ turn_id: string }> {
  return request(`/api/v1/chat/${turnId}/feedback`, { method: 'POST', body: JSON.stringify({ rating, comment }) })
}
export async function listSessions(): Promise<SessionSummary[]> {
  return asList<SessionSummary>(await request<unknown>('/api/v1/sessions'))
}
export function getSession(id: string): Promise<SessionDetail> {
  return request(`/api/v1/sessions/${id}`)
}