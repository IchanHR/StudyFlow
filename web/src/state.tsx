import { createContext, useCallback, useContext, useEffect, useRef, useState, type ReactNode } from 'react'
import { api, errorMessage } from './client'
import type { Configuration, DocumentCardData, Job } from './types'

export function useLocal<T extends string>(key: string, initial: T) {
  const [value, setValue] = useState(() => {
    try { return (localStorage.getItem('studyflow.' + key) as T | null) ?? initial } catch { return initial }
  })
  useEffect(() => {
    try { localStorage.setItem('studyflow.' + key, value) } catch { /* Browser storage can be disabled. */ }
  }, [key, value])
  return [value, setValue] as const
}

export function useStudySession<T>(key: string, signature: string, initial: () => T) {
  const storageKey = 'studyflow.session.' + key
  const [state, setState] = useState<T>(() => {
    try {
      const raw = sessionStorage.getItem(storageKey)
      if (raw) {
        const saved: { signature: string; state: T } = JSON.parse(raw)
        if (saved.signature === signature) return saved.state
      }
    } catch { /* A new session also works when storage is unavailable. */ }
    return initial()
  })
  useEffect(() => {
    try { sessionStorage.setItem(storageKey, JSON.stringify({ signature, state })) } catch { /* Session remains in memory. */ }
  }, [state, storageKey, signature])
  const update = useCallback((change: Partial<T>) => setState((previous) => ({ ...previous, ...change })), [])
  return [state, update] as const
}

export function clearStudySessions(documentId: string) {
  try {
    for (const kind of ['flashcards', 'quiz']) sessionStorage.removeItem('studyflow.session.' + kind + '.' + documentId)
  } catch { /* Browser storage can be disabled. */ }
}

export function useLoad<T>(path: string | null, revision = 0) {
  const [state, setState] = useState<{ path: string; value?: T; error?: string } | null>(null)
  const [retry, setRetry] = useState(0)
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    api<T>(path, { signal: controller.signal }).then(
      (value) => setState({ path, value }),
      (error) => { if (!controller.signal.aborted) setState({ path, error: errorMessage(error) }) },
    )
    return () => controller.abort()
  }, [path, retry, revision])
  const active = state?.path === path ? state : null
  return { value: active?.value, error: active?.error, loading: Boolean(path && !active), retry: () => {
    setState(null)
    setRetry((previous) => previous + 1)
  } }
}

interface FlowState {
  config?: Configuration
  configError?: string
  refreshModels: () => void
  documents: DocumentCardData[]
  libraryError?: string
  libraryLoading: boolean
  active: string
  setActive: (id: string) => void
  theme: 'light' | 'dark'
  toggleTheme: () => void
  job: Job | null
  busy: boolean
  run: (start: () => Promise<Job>) => Promise<Job>
  refresh: () => void
  revision: number
  notice: { message: string; error: boolean } | null
  notify: (message: string, error?: boolean) => void
  clearNotice: () => void
}

const Context = createContext<FlowState | null>(null)
export function useFlow() {
  const value = useContext(Context)
  if (!value) throw new Error('StudyFlow provider is missing.')
  return value
}

export function FlowProvider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useLocal<'light' | 'dark'>('theme', 'light')
  const [active, setActive] = useLocal<string>('active', '')
  const [revision, setRevision] = useState(0)
  const configuration = useLoad<Configuration>('/config')
  const library = useLoad<DocumentCardData[]>('/documents', revision)
  const [job, setJob] = useState<Job | null>(null)
  const [busy, setBusy] = useState(false)
  const claimingJob = useRef(false)
  const [notice, setNotice] = useState<FlowState['notice']>(null)
  const refresh = () => setRevision((previous) => previous + 1)
  const notify = (message: string, error = false) => setNotice({ message, error })

  useEffect(() => {
    document.documentElement.dataset.theme = theme
    document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'dark' ? '#0d0f14' : '#f8f9fc')
  }, [theme])
  useEffect(() => { document.title = configuration.value?.name ?? 'StudyFlow' }, [configuration.value?.name])
  useEffect(() => {
    if (!notice) return
    const timer = window.setTimeout(() => setNotice(null), notice.error ? 8500 : 4800)
    return () => window.clearTimeout(timer)
  }, [notice])
  useEffect(() => {
    let alive = true
    api<Job | null>('/jobs/active').then((current) => {
      if (alive && current && !claimingJob.current) {
        void run(() => Promise.resolve(current)).catch((error) => notify(errorMessage(error), true))
      }
    }).catch(() => {})
    return () => { alive = false }
  }, [])

  async function run(start: () => Promise<Job>) {
    if (claimingJob.current) throw new Error('A study task is already running.')
    claimingJob.current = true
    setBusy(true)
    try {
      let current = await start()
      setJob(current)
      while (current.status === 'queued' || current.status === 'running') {
        await new Promise((resolve) => setTimeout(resolve, 380))
        current = await api<Job>('/jobs/' + current.id)
        setJob(current)
      }
      if (current.status === 'failed') throw new Error(current.error ?? 'The study task failed.')
      refresh()
      return current
    } finally {
      claimingJob.current = false
      setBusy(false)
      setJob(null)
    }
  }

  return <Context.Provider value={{
    config: configuration.value, configError: configuration.error, refreshModels: configuration.retry,
    documents: library.value ?? [], libraryError: library.error, libraryLoading: library.loading,
    active, setActive, theme, toggleTheme: () => setTheme(theme === 'light' ? 'dark' : 'light'),
    job, busy, run, refresh, revision, notice, notify, clearNotice: () => setNotice(null),
  }}>{children}</Context.Provider>
}
