export type SummaryKey = 'lead' | 'textrank' | 'bart' | 't5' | 'zero'
export type ConceptKey = 'lexical' | 'entities' | 'nouns' | 'keybert'
export type QuestionKey = 'cloze' | 'questions'
export type Tab = 'summary' | 'concepts' | 'flashcards' | 'quiz'
export type FileType = 'PDF' | 'PPTX' | 'TXT'

export interface Source {
  reference: string
  text: string
}

export interface Summary {
  model: SummaryKey
  parts: { text: string; references: string[] }[]
  original_words: number
  summary_words: number
  compression: number | null
  seconds: number
  extractive: boolean
  merged: boolean
  text: string
  settings?: SummarySettings
}

export interface Concept {
  text: string
  score: number
  method: ConceptKey
  sources: Source[]
}

export interface Question {
  identity: string
  text: string
  expected: string
  source: Source
  passage: string
  method: QuestionKey
}

export interface Check {
  status: 'Verified' | 'Rejected'
  predicted: string
  exact: boolean
  f1: number
  confidence: number | null
  reason: string
}

export interface Rules {
  mode: 'exact' | 'exact_or_f1'
  min_f1: number
  min_confidence: number
  remove_articles: boolean
}

export interface DocumentCardData {
  id: string
  name: string
  filename: string
  file_type: FileType
  file_size: number
  created_at: string
  updated_at: string
  word_count: number
  source_count: number
  sample: boolean
  summary_models: SummaryKey[]
  counts: { summaries: number; concepts: number; questions: number; verified: number; flashcard_sessions: number; quiz_sessions: number }
}

export interface StudyDocument extends Omit<DocumentCardData, 'summary_models' | 'counts'> {
  units: Source[]
  warnings: string[]
  seconds: number
  summaries: Partial<Record<SummaryKey, Summary>>
  concepts: Partial<Record<ConceptKey, Concept[]>>
  questions: Question[]
  verification: Record<string, Check>
  rules: Rules
  study_revision?: string
}

export interface Model {
  key: string
  name: string
  purpose: string
  kind: 'Pretrained' | 'Fine-tuned' | 'Algorithm'
  ready: boolean
  detail: string
  status: string
  weight_bytes: number | null
  checkpoint: string | null
  trained_steps: number | null
  device: string
}

export interface Configuration {
  name: string
  device: string
  device_error: string | null
  models: Model[]
  hosted: boolean
}

export interface Job {
  id: string
  operation: 'upload' | 'summary' | 'concepts' | 'questions' | 'verify'
  document_id: string | null
  model_key: string | null
  status: 'queued' | 'running' | 'done' | 'failed'
  stage: string
  progress: number | null
  elapsed: number
  error: string | null
}

export interface SummarySettings {
  model: SummaryKey
  k: number
  second_stage: boolean
}

export const summaries: Record<SummaryKey, string> = {
  lead: 'Lead-k', textrank: 'TextRank', bart: 'BART-base', t5: 'T5-base', zero: 'Zero-shot LLM',
}

export const concepts: Record<ConceptKey, string> = {
  lexical: 'TF-IDF keyphrases', entities: 'spaCy named entities', nouns: 'TF-IDF noun phrases', keybert: 'KeyBERT',
}

export const questionMethods: Record<QuestionKey, string> = { cloze: 'Rule-based cloze', questions: 'Answer-aware T5' }
export const tabNames: Record<Tab, string> = { summary: 'Summary', concepts: 'Key Concepts', flashcards: 'Flashcards', quiz: 'Practice Quiz' }

export type Row = Record<string, string | number | null | undefined>
export type Task = 'summary' | 'concept' | 'question'
export interface Metric extends Row {
  task: Task
  dataset: string
  model: string
  examples: number
}

export interface ResearchRun {
  created_at: string
  device: string
  hardware?: { platform: string; cpu: string; cuda_gpu: string | null }
  files: string[]
  rating_form: boolean
  output_count: number
  metrics: Metric[]
  skipped: string[]
}

export interface ResearchOutput {
  output: string | string[]
  reference: string | string[]
  source: string
  source_ranges?: string[][]
  attribution?: string
  verification_status?: string
  verification_reason?: string
  expected_answer?: string
  qa_answer?: string
}
