import { asList, request } from './client'
import type { KbItem } from './types'

export async function listKbs(): Promise<KbItem[]> {
  return asList<KbItem>(await request<unknown>('/api/v1/kb'))
}