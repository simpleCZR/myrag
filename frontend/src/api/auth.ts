import type { TokenPair, UserInfo } from './types'
import { request, tokens } from './client'

export async function login(username: string, password: string): Promise<UserInfo> {
  const pair = await request<TokenPair>('/api/v1/auth/login', { method: 'POST', body: JSON.stringify({ username, password }) }, { auth: false })
  tokens.access = pair.access_token
  tokens.refresh = pair.refresh_token
  return pair.user
}