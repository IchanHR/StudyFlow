import { AnimatePresence, motion, useReducedMotion } from 'motion/react'
import { ArrowRight, BookOpen, Check, ChevronLeft, ChevronRight, CircleCheck, Eye, EyeOff, Maximize2, Minimize2, RotateCcw, Shuffle, Trophy, X } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { errorMessage, post } from './client'
import { useFlow, useStudySession } from './state'
import type { Question, Rules, Source } from './types'
import { Badge, Button, cn, ErrorState, IconButton, Progress } from './ui'

export type JumpToSource = (reference: string, passage?: string) => void

export function SourceButton({ source, onSource }: { source: Source; onSource: JumpToSource }) {
  return <button className="reference-chip" type="button" onClick={() => onSource(source.reference, source.text)}><BookOpen size={13} aria-hidden />{source.reference}</button>
}

function Evidence({ question, onSource, showPassage = true }: { question: Question; onSource: JumpToSource; showPassage?: boolean }) {
  return <div className="answer-evidence"><p className="overline">Expected answer</p><strong>{question.expected}</strong>
    <blockquote>{question.source.text}</blockquote><SourceButton source={question.source} onSource={onSource} />
    {showPassage && question.passage !== question.source.text && <details className="disclosure"><summary>Read surrounding source</summary><p>{question.passage}</p></details>}
  </div>
}

function useRecordAttempt(documentId: string, kind: 'flashcards' | 'quiz') {
  const { refresh, notify } = useFlow()
  return (attempt: string) => {
    void post('/documents/' + documentId + '/activity', { kind, attempt }).then(refresh)
      .catch((error) => notify(errorMessage(error), true))
  }
}

function ResultStats({ rows }: { rows: { label: string; value: number | string }[] }) {
  return <dl className="result-stats">{rows.map(({ label, value }) => <div key={label}><dd>{value}</dd><dt>{label}</dt></div>)}</dl>
}

function shuffled<T>(items: T[]) {
  const result = [...items]
  for (let index = result.length - 1; index > 0; index--) {
    const other = Math.floor(Math.random() * (index + 1))
    const selected = result[other]
    result[other] = result[index]
    result[index] = selected
  }
  return result
}

interface FlashSession {
  order: string[]
  index: number
  revealed: boolean
  marks: Record<string, boolean>
  completed: boolean
  attempt: string
}

const newDeck = (cards: Question[]): FlashSession => ({
  order: cards.map((card) => card.identity), index: 0, revealed: false, marks: {}, completed: false, attempt: crypto.randomUUID(),
})

export function Flashcards({ cards, documentId, signature, onSource }: { cards: Question[]; documentId: string; signature: string; onSource: JumpToSource }) {
  const [session, update] = useStudySession('flashcards.' + documentId, signature, () => newDeck(cards))
  const [focusMode, setFocusMode] = useState(false)
  const reducedMotion = useReducedMotion()
  const record = useRecordAttempt(documentId, 'flashcards')
  const focusButton = useRef<HTMLButtonElement>(null)
  const flashView = useRef<HTMLElement>(null)
  const { index, revealed, marks, completed, attempt } = session
  const available = new Map(cards.map((card) => [card.identity, card]))
  const deck = session.order.map((id) => available.get(id)!)
  const reviewed = Object.keys(marks).length
  const correct = Object.values(marks).filter(Boolean).length
  const difficult = deck.filter((card) => marks[card.identity] === false)
  const card = deck[index]

  function go(next: number) {
    if (next < 0 || next >= deck.length) return
    update({ index: next, revealed: false })
  }

  function reset(next: Question[]) {
    update(newDeck(next))
  }

  function finish() {
    update({ completed: true })
    record(attempt)
  }

  function fullscreen(open: boolean) {
    setFocusMode(open)
    if (open) void flashView.current?.requestFullscreen?.().catch(() => {})
    else if (document.fullscreenElement === flashView.current) void document.exitFullscreen().catch(() => {})
  }

  useEffect(() => {
    function keys(event: KeyboardEvent) {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey || document.querySelector('dialog[open], [role=alertdialog]')) return
      const target = event.target as HTMLElement
      if (event.key === 'Escape' && focusMode) { fullscreen(false); return }
      if (completed || target.closest('input, textarea, select, [contenteditable]')) return
      if (event.code === 'Space' && !target.closest('button, a, summary')) { event.preventDefault(); update({ revealed: !revealed }) }
      if (event.key === 'ArrowLeft' && index > 0) { event.preventDefault(); update({ index: index - 1, revealed: false }) }
      if (event.key === 'ArrowRight' && index < deck.length - 1) { event.preventDefault(); update({ index: index + 1, revealed: false }) }
    }
    window.addEventListener('keydown', keys)
    return () => window.removeEventListener('keydown', keys)
  }, [completed, deck.length, focusMode, index, revealed, update])
  useEffect(() => { if (focusMode) focusButton.current?.focus() }, [focusMode])
  useEffect(() => {
    function syncFullscreen() { if (!document.fullscreenElement) setFocusMode(false) }
    document.addEventListener('fullscreenchange', syncFullscreen)
    return () => document.removeEventListener('fullscreenchange', syncFullscreen)
  }, [])

  const showSource: JumpToSource = (reference, passage) => {
    fullscreen(false)
    onSource(reference, passage)
  }
  return <section ref={flashView} className={cn('learning flash-learning', focusMode && 'learning-focus')} aria-label="Flashcard study">
    <div className="learning-inner">
      <div className="learning-header"><div><h2>Flashcards</h2><p>{deck.length} verified {deck.length === 1 ? 'card' : 'cards'}</p></div>
        <div className="inline-actions">
          <IconButton icon={Shuffle} label="Shuffle cards" disabled={completed || deck.length < 2} onClick={() => {
            update({ order: shuffled(session.order), index: 0, revealed: false })
          }} />
          <Button className="focus-mode-button" size="icon" variant="ghost" ref={focusButton} aria-label={focusMode ? 'Exit fullscreen study' : 'Fullscreen study'}
            title={focusMode ? 'Exit fullscreen study' : 'Fullscreen study'} onClick={() => fullscreen(!focusMode)}>
            {focusMode ? <Minimize2 size={18} aria-hidden /> : <Maximize2 size={18} aria-hidden />}</Button>
        </div></div>
      {completed ? <div className="surface completion"><span className="empty-icon"><Trophy size={25} aria-hidden /></span><h3>Flashcard session complete</h3>
        <ResultStats rows={[{ label: 'Reviewed', value: reviewed }, { label: 'Correct', value: correct }, { label: 'Incorrect', value: difficult.length },
          { label: 'Accuracy', value: reviewed ? Math.round(correct / reviewed * 100) + '%' : '—' }]} />
        <div className="inline-actions"><Button onClick={() => reset(cards)}><RotateCcw size={16} aria-hidden />Restart session</Button>
          {difficult.length > 0 && <Button variant="primary" onClick={() => reset(difficult)}>Review incorrect cards</Button>}</div></div>
        : <><div className="learning-progress"><div><strong>Card {index + 1} of {deck.length}</strong><span>{reviewed} reviewed</span></div>
          <Progress label="Cards reviewed" value={reviewed / deck.length} /></div>
          <div className="flash-stage"><AnimatePresence mode="wait" initial={false}><motion.div key={card.identity + (revealed ? '-back' : '-front')}
            className={cn('flash-card', revealed && 'flash-back')} initial={reducedMotion ? false : { opacity: 0, rotateY: revealed ? -75 : 55 }}
            animate={{ opacity: 1, rotateY: 0 }} exit={reducedMotion ? undefined : { opacity: 0, rotateY: revealed ? -50 : 75 }}
            transition={{ duration: reducedMotion ? 0 : 0.22 }} aria-live="polite">
            <div className="flash-card-top"><Badge tone={revealed ? 'success' : 'accent'}>{revealed ? <><CircleCheck size={13} aria-hidden />Verified answer</> : 'Question'}</Badge>
              <span>{card.source.reference}</span></div>
            {revealed ? <Evidence question={card} onSource={showSource} /> : <p className="flash-question">{card.text}</p>}
            <div className="flash-card-bottom"><Button onClick={() => update({ revealed: !revealed })}>{revealed ? <EyeOff size={16} aria-hidden /> : <Eye size={16} aria-hidden />}
              {revealed ? 'Hide answer' : 'Reveal answer'}</Button><span className="keyboard-hint"><kbd>Space</kbd></span></div>
          </motion.div></AnimatePresence></div>
          {revealed && <div className="flash-marks"><Button aria-pressed={marks[card.identity] === false} onClick={() => update({ marks: { ...marks, [card.identity]: false } })}><X size={16} aria-hidden />Incorrect</Button>
            <Button aria-pressed={marks[card.identity] === true} onClick={() => update({ marks: { ...marks, [card.identity]: true } })}><Check size={16} aria-hidden />Correct</Button></div>}
          <div className="learning-nav"><Button disabled={index === 0} onClick={() => go(index - 1)}><ChevronLeft size={17} aria-hidden />Previous</Button>
            {index === deck.length - 1 ? <Button variant="primary" disabled={!reviewed} onClick={finish}>Finish session</Button> : <Button onClick={() => go(index + 1)}>Next<ChevronRight size={17} aria-hidden /></Button>}</div></>}
    </div>
  </section>
}

type QuizAnswer = { response: string; status: 'correct' | 'incorrect' | 'skipped'; f1?: number }
type QuizSession = { index: number; value: string; answers: Record<string, QuizAnswer>; attempt: string }
const newQuiz = (): QuizSession => ({ index: 0, value: '', answers: {}, attempt: crypto.randomUUID() })

export function Quiz({ cards, documentId, signature, rules, onSource }: { cards: Question[]; documentId: string; signature: string; rules: Rules; onSource: JumpToSource }) {
  const [{ index, value, answers, attempt }, update] = useStudySession('quiz.' + documentId, signature, newQuiz)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [review, setReview] = useState(false)
  const input = useRef<HTMLTextAreaElement>(null)
  const record = useRecordAttempt(documentId, 'quiz')
  const card = cards[index]
  const answer = card && answers[card.identity]
  const completed = index === cards.length
  const correct = Object.values(answers).filter((result) => result.status === 'correct').length
  const incorrect = Object.values(answers).filter((result) => result.status === 'incorrect').length
  const skipped = Object.values(answers).filter((result) => result.status === 'skipped').length

  useEffect(() => { if (index > 0 && !completed) input.current?.focus() }, [index, completed])
  async function submit() {
    if (!value.trim() || busy) return
    setBusy(true); setError('')
    try {
      const result = await post<{ correct: boolean; f1: number }>('/documents/' + documentId + '/grade', { question_id: card.identity, answer: value })
      update({ answers: { ...answers, [card.identity]: { response: value, status: result.correct ? 'correct' : 'incorrect', f1: result.f1 } } })
    } catch (error) { setError(errorMessage(error)) }
    finally { setBusy(false) }
  }

  return <section className="learning quiz-learning"><div className="learning-header"><div><h2>Practice quiz</h2><p>Short-answer questions with source evidence.</p></div><Badge tone="accent">{cards.length} questions</Badge></div>
    {completed ? <><div className="surface completion"><span className="empty-icon"><Trophy size={25} aria-hidden /></span><h3>Quiz complete</h3>
      <p>{correct} of {cards.length} questions matched.</p>
      <ResultStats rows={[{ label: 'Correct', value: correct }, { label: 'Incorrect', value: incorrect }, { label: 'Skipped', value: skipped },
        { label: 'Accuracy on answered', value: correct + incorrect ? Math.round(correct / (correct + incorrect) * 100) + '%' : '—' }]} />
      <div className="inline-actions"><Button onClick={() => setReview(!review)}>{review ? 'Hide review' : 'Review answers'}</Button>
        <Button variant="primary" onClick={() => { update(newQuiz()); setReview(false) }}><RotateCcw size={16} aria-hidden />Retry quiz</Button></div></div>
      {review && <div className="quiz-review">{cards.map((item, position) => {
        const result = answers[item.identity]
        return <details className="surface disclosure" key={item.identity}><summary>Question {position + 1} · {result.status}</summary>
          <p>{item.text}</p>{result.response && <p><strong>Your answer:</strong> {result.response}</p>}<Evidence question={item} onSource={onSource} /></details>
      })}</div>}</>
      : <><div className="learning-progress"><div><strong>Question {index + 1} of {cards.length}</strong><span>{Object.keys(answers).length} completed</span></div>
        <Progress label="Quiz progress" value={Object.keys(answers).length / cards.length} /></div>
        <div className="surface quiz-card"><p className="quiz-question">{card.text}</p>
          {error && <ErrorState>{error}</ErrorState>}
          {answer ? <><div className={cn('notice', answer.status === 'correct' ? 'notice-success' : 'notice-neutral')} role="status">
            {answer.status === 'correct' ? <Check size={18} aria-hidden /> : <ArrowRight size={18} aria-hidden />}
            <div><strong>{answer.status === 'correct' ? 'Answer matched' : answer.status === 'incorrect' ? 'Answer differed' : 'Question skipped'}</strong>
              {answer.response && <p>Your answer: {answer.response}{answer.f1 !== undefined ? ' · Token F1 ' + answer.f1.toFixed(2) : ''}</p>}</div></div>
            <Evidence question={card} onSource={onSource} /><p className="field-help">Automatic grading uses {rules.mode === 'exact' ? 'normalized exact match' : 'normalized exact match or token overlap'}. Equivalent phrasing can receive a different grade.</p>
            <div className="quiz-actions"><Button variant="primary" onClick={() => {
              if (index + 1 === cards.length) record(attempt)
              update({ index: index + 1, value: '' })
            }}>{index === cards.length - 1 ? 'See results' : 'Next question'}<ArrowRight size={16} aria-hidden /></Button></div></>
            : <form className="quiz-form" onSubmit={(event) => { event.preventDefault(); void submit() }}>
              <label className="field">Your answer<textarea ref={input} maxLength={4000} required rows={3} value={value} onChange={(e) => update({ value: e.target.value })} placeholder="Type a short answer…" /></label>
              <div className="quiz-actions"><Button disabled={busy} onClick={() => {
                setError(''); update({ answers: { ...answers, [card.identity]: { response: '', status: 'skipped' } } })
              }}>Skip question</Button><Button variant="primary" type="submit" disabled={!value.trim() || busy}>{busy ? 'Checking…' : 'Submit answer'}</Button></div></form>}</div></>}
  </section>
}
