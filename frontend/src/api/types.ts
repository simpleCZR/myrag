// 与后端契约逐字对齐：auth.py / chat.py / sessions.py / kb.py / translator.py / constants.py
export interface ApiResponse<T> { code: number; message: string; data: T }
export interface UserInfo { id: string; username: string; role: string; tenant_id: string }
export interface TokenPair { access_token: string; refresh_token: string; expires_in: number; user: UserInfo }
export interface Refreshed { access_token: string; expires_in: number }
export interface SessionSummary { id: string; title: string; created_at: string; updated_at: string; turn_count: number }
export interface TurnItem { id: string; seq: number; question: string; answer: string; route: string | null; status: string; stop_reason: string | null; created_at: string; finished_at: string | null }
export interface SessionDetail extends SessionSummary { user_id: string | null; turns: TurnItem[] }
export interface KbItem { id: string; name: string; description: string; embed_model_ver: string; created_at: string }
export interface ChatRequest { query: string; session_id?: string | null; kb_id?: string | null; stream?: boolean }
export type Citation = Record<string, unknown>
export interface Interrupt { call_id: string; name: string; args_masked: Record<string, unknown>; reason: string; turn_id?: string; expires_at?: string }
export interface ToolCall { call_id: string; name: string; args_masked: Record<string, unknown> }
export interface ToolResult { call_id: string; name: string; status: string; preview: string }
export interface Degraded { reason: string; fallback: string }
export interface TurnEnd { turn_id: string; session_id: string; answer?: string; citations?: Citation[]; degraded?: Degraded[]; [k: string]: unknown }
export type SSEFrame =
  | { event: 'token'; data: { text: string } }
  | { event: 'citation'; data: Citation }
  | { event: 'table_result' | 'sub_query'; data: Record<string, unknown> }
  | { event: 'degraded'; data: Degraded }
  | { event: 'turn_end'; data: TurnEnd }
  | { event: 'error'; data: { code: number; message: string } }
  | { event: 'step'; data: { index: number; max_steps: number } }
  | { event: 'tool_call'; data: ToolCall }
  | { event: 'tool_result'; data: ToolResult }
  | { event: 'interrupt'; data: Interrupt }
