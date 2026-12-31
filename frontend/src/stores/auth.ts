import { computed, ref } from 'vue'
import { defineStore } from 'pinia'
import { login as apiLogin } from '../api/auth'
import { LOGOUT_EVENT, clearTokens, tokens } from '../api/client'
import type { UserInfo } from '../api/types'

const KEY_U = 'myrag.user'
function readUser(): UserInfo | null {
  if (!tokens.access) return null
  try {
    const s = sessionStorage.getItem(KEY_U)
    const u = s ? (JSON.parse(s) as UserInfo) : null
    return u && typeof u.id === 'string' ? u : null
  } catch { return null }
}

export const useAuth = defineStore('auth', () => {
  const user = ref<UserInfo | null>(readUser())
  const loggedIn = computed(() => !!tokens.access && !!user.value)
  async function login(username: string, password: string) {
    user.value = await apiLogin(username, password)
    sessionStorage.setItem(KEY_U, JSON.stringify(user.value))
  }
  function logout() { clearTokens(); sessionStorage.removeItem(KEY_U); user.value = null }
  window.addEventListener(LOGOUT_EVENT, logout)
  return { user, loggedIn, login, logout }
})