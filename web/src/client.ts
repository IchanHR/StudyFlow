import type { Job, SummarySettings } from './types'

function failure(detail: unknown) {
  if (typeof detail === 'string') return detail
  if (Array.isArray(detail)) return detail.map((error) => error.msg as string).join(' ')
  return 'The study server returned an unexpected response.'
}

export async function api<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  headers.set('X-StudyFlow', '1')
  if (typeof options.body === 'string') headers.set('Content-Type', 'application/json')
  const response = await fetch('/api' + path, { ...options, headers })
  if (!response.ok) {
    const error = await response.json().catch(() => null)
    throw new Error(error ? failure(error.detail) : 'The study server is unavailable.')
  }
  if (response.status === 204) return undefined as T
  return response.json()
}

export const post = <T,>(path: string, body: unknown) => api<T>(path, { method: 'POST', body: JSON.stringify(body) })

export function uploadFile(file: File, summary: SummarySettings | null, progress: (fraction: number) => void) {
  return new Promise<Job>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', '/api/documents/upload')
    xhr.setRequestHeader('X-StudyFlow', '1')
    xhr.responseType = 'json'
    xhr.upload.onprogress = (event) => { if (event.lengthComputable) progress(event.loaded / event.total) }
    xhr.onerror = () => reject(new Error('Could not send the file to the study server.'))
    xhr.onload = () => xhr.status === 202
      ? resolve(xhr.response as Job)
      : reject(new Error(failure(xhr.response?.detail)))
    const form = new FormData()
    form.set('file', file)
    if (summary) form.set('summary', JSON.stringify(summary))
    xhr.send(form)
  })
}

export function saveText(contents: string, filename: string, type = 'text/plain') {
  const url = URL.createObjectURL(new Blob([contents], { type }))
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  setTimeout(() => URL.revokeObjectURL(url), 500)
}

export async function copyText(contents: string) {
  if (navigator.clipboard) return navigator.clipboard.writeText(contents)
  const field = document.createElement('textarea')
  field.value = contents
  field.style.position = 'fixed'
  field.style.opacity = '0'
  document.body.append(field)
  field.select()
  const copied = document.execCommand('copy')
  field.remove()
  if (!copied) throw new Error('Clipboard access is unavailable in this browser.')
}

export const readableDate = (date: string) => new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' }).format(new Date(date))
export const formattedNumber = (value: number) => new Intl.NumberFormat().format(value)
export const formatBytes = (size: number) => size >= 1024 ** 2 ? (size / 1024 ** 2).toFixed(1) + ' MB' : Math.max(1, Math.round(size / 1024)) + ' KB'
export const errorMessage = (error: unknown) => error instanceof Error ? error.message : String(error)
