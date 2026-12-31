<script setup lang="ts">
import { ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { useAuth } from '../stores/auth'
import { ApiError } from '../api/client'

const username = ref('')
const password = ref('')
const error = ref('')
const busy = ref(false)
const auth = useAuth()
const router = useRouter()
const route = useRoute()

async function submit() {
  busy.value = true
  error.value = ''
  try {
    await auth.login(username.value.trim(), password.value)
    const next = typeof route.query.next === 'string' ? route.query.next : '/'
    await router.push(next)
  } catch (e) {
    error.value = e instanceof ApiError ? `${e.message}（${e.code}）` : e instanceof Error ? e.message : String(e)
  } finally {
    busy.value = false
  }
}
</script>

<template>
  <main class="login">
    <form class="card" @submit.prevent="submit">
      <h1>myrag 登录</h1>
      <label>用户名<input v-model="username" maxlength="128" autocomplete="username" required /></label>
      <label>密码<input v-model="password" type="password" maxlength="72" autocomplete="current-password" required /></label>
      <p v-if="error" class="error">{{ error }}</p>
      <button type="submit" :disabled="busy">{{ busy ? '登录中…' : '登录' }}</button>
    </form>
  </main>
</template>

<style scoped>
.login { min-height: 100%; display: grid; place-items: center; }
.card { display: grid; gap: 12px; width: 320px; padding: 24px; background: var(--card); border: 1px solid var(--line); border-radius: 10px; }
h1 { margin: 0; font-size: 20px; }
label { display: grid; gap: 4px; font-size: 13px; }
</style>