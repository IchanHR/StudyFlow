import { BookOpen, BrainCircuit, ChevronLeft, ChevronRight, CircleAlert, ClipboardCheck, Copy, Download, FileText, Layers3, PanelLeft, PanelRight, RefreshCw, ShieldCheck, Sparkles } from 'lucide-react'
import { useEffect, useState, type ReactNode } from 'react'
import { Link, Navigate, useParams } from 'react-router-dom'
import { copyText, errorMessage, formattedNumber, post, saveText } from './client'
import { Flashcards, Quiz, SourceButton, type JumpToSource } from './learning'
import { SummaryControls } from './library'
import { useFlow, useLoad } from './state'
import { concepts, questionMethods, summaries, tabNames, type ConceptKey, type Job, type QuestionKey, type Rules, type StudyDocument, type Summary, type SummaryKey, type SummarySettings, type Tab } from './types'
import { Badge, Button, cn, EmptyState, ErrorState, FileIcon, IconButton, Loading, ProcessingIndicator, SearchField, Select } from './ui'

const tabs = [
  { key: 'summary', icon: BookOpen }, { key: 'concepts', icon: BrainCircuit },
  { key: 'flashcards', icon: Layers3 }, { key: 'quiz', icon: ClipboardCheck },
] as const

const ready = (model: { ready: boolean } | undefined) => model?.ready !== false

function Highlight({ text, match }: { text: string; match: string }) {
  if (!match) return <>{text}</>
  const offset = text.toLowerCase().indexOf(match.toLowerCase())
  if (offset < 0) return <>{text}</>
  return <>{text.slice(0, offset)}<mark>{text.slice(offset, offset + match.length)}</mark>{text.slice(offset + match.length)}</>
}

function SourcePanel({ document, pointer, passage, move }: { document: StudyDocument; pointer: number; passage: string; move: (value: number) => void }) {
  const [query, setQuery] = useState('')
  const term = query.trim().toLowerCase()
  const matching = term ? document.units.map((unit, index) => ({ unit, index }))
    .filter(({ unit }) => unit.text.toLowerCase().includes(term) || unit.reference.toLowerCase().includes(term)) : []
  const source = document.units[pointer]
  return <aside className="workspace-panel source-panel" id="source-panel" aria-label="Source material">
    <div className="panel-heading"><div><BookOpen size={17} aria-hidden /><h2>Source material</h2></div></div>
    <div className="panel-body">
      <div className="source-file"><FileIcon type={document.file_type} /><div><strong>{document.filename}</strong><small>{document.units.length} readable source {document.units.length === 1 ? 'unit' : 'units'}</small></div></div>
      <SearchField value={query} onChange={setQuery} placeholder="Search source" />
      {term && <div className="source-matches"><small>{matching.length} matching {matching.length === 1 ? 'unit' : 'units'}</small>
        {matching.map(({ unit, index }) => <button key={unit.reference} type="button" onClick={() => move(index)}
          aria-pressed={index === pointer}>{unit.reference}</button>)}</div>}
      <div className="source-navigation"><IconButton label="Previous source unit" icon={ChevronLeft} disabled={pointer === 0} onClick={() => move(pointer - 1)} />
        <Select aria-label="Source unit" value={pointer} onChange={(e) => move(Number(e.target.value))}>{document.units.map((unit, index) =>
          <option key={unit.reference} value={index}>{unit.reference}</option>)}</Select>
        <IconButton label="Next source unit" icon={ChevronRight} disabled={pointer === document.units.length - 1} onClick={() => move(pointer + 1)} /></div>
      <div className="source-reading" tabIndex={0}><Highlight text={source.text} match={passage || term} /></div>
      {document.warnings.length > 0 && <details className="disclosure"><summary>Extraction warnings ({document.warnings.length})</summary>
        <ul>{document.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></details>}
    </div>
  </aside>
}

function ReadableText({ text }: { text: string }) {
  const lines = text.split('\n')
  const blocks: ReactNode[] = []
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index].trim()
    if (!line) continue
    if (/^[-*•]\s/.test(line)) {
      const items = [line.slice(2)]
      while (index + 1 < lines.length && /^[-*•]\s/.test(lines[index + 1].trim())) items.push(lines[++index].trim().slice(2))
      blocks.push(<ul key={index}>{items.map((item, position) => <li key={position}>{item}</li>)}</ul>)
    } else if (/^#{1,6}\s/.test(line)) {
      blocks.push(<h4 key={index}>{line.replace(/^#{1,6}\s+/, '')}</h4>)
    } else blocks.push(<p key={index}>{line}</p>)
  }
  return blocks.length ? blocks : <p className="muted">The model returned no text for this chunk.</p>
}

export function SummaryViewer({ result, name, onSource, compact = false }: { result: Summary; name: string; onSource?: JumpToSource; compact?: boolean }) {
  const { notify } = useFlow()
  const stats = [
    ['Source words', formattedNumber(result.original_words)], ['Summary words', formattedNumber(result.summary_words)],
    ['Compression', result.compression ? result.compression.toFixed(2) + '×' : '—'], ['Generation time', result.seconds.toFixed(2) + ' s'],
  ]
  return <article className={cn('surface summary-document', compact && 'summary-compact')}>
    <div className="summary-header"><div><Badge tone="accent">{summaries[result.model]}</Badge><h2>{compact ? summaries[result.model] : name}</h2></div>
      <div className="inline-actions"><IconButton label="Copy summary" icon={Copy} onClick={() => {
        void copyText(result.text).then(() => notify('Summary copied.')).catch((error) => notify(errorMessage(error), true))
      }} /><IconButton label="Download summary" icon={Download} onClick={() => saveText(result.text, 'summary.txt')} /></div></div>
    <dl className="summary-stats">{stats.map(([label, value]) => <div key={label}><dt>{label}</dt><dd>{value}</dd></div>)}</dl>
    {!result.extractive && <div className="notice notice-neutral"><CircleAlert size={16} aria-hidden /><div>Source ranges show the passages supplied to the model. Check generated claims against the source.{result.merged && ' A second pass condensed the draft.'}</div></div>}
    <div className="summary-prose">{result.parts.map((part, index) => <div className="summary-part" key={index}>
      <ReadableText text={part.text} /><div className="reference-list">{part.references.map((reference) => onSource
        ? <button className="reference-chip" key={reference} onClick={() => onSource(reference, result.extractive ? part.text : '')}><BookOpen size={13} aria-hidden />{reference}</button>
        : <span className="reference-chip" key={reference}>{reference}</span>)}</div></div>)}</div>
  </article>
}

function ConceptsView({ document, method, onSource, run, busy, showTools }: {
  document: StudyDocument; method: ConceptKey; onSource: JumpToSource; run: () => void; busy: boolean; showTools: () => void
}) {
  const [search, setSearch] = useState('')
  const [filter, setFilter] = useState<ConceptKey | 'all'>('all')
  const [sort, setSort] = useState('rank')
  const available = Object.keys(document.concepts) as ConceptKey[]
  const selected = filter === 'all' ? available : available.filter((key) => key === filter)
  const lower = search.trim().toLowerCase()
  if (!available.length) return <div className="surface"><EmptyState icon={BrainCircuit} title="Extract key concepts"
    detail="Identify important terms and trace them to the sentences they came from."
    action={<div className="inline-actions"><Button variant="primary" disabled={busy} onClick={run}><Sparkles size={16} aria-hidden />Extract concepts</Button><Button onClick={showTools}>Choose a method</Button></div>} /></div>
  return <div className="concepts-view">
    <div className="section-heading"><div><h2>Key concepts</h2><p>Compare extracted terms and their supporting evidence.</p></div></div>
    <div className="filter-bar concept-filter"><SearchField value={search} onChange={setSearch} placeholder="Search concepts" />
      <Select aria-label="Filter extraction method" value={filter} onChange={(e) => setFilter(e.target.value as typeof filter)}><option value="all">All extracted methods</option>
        {available.map((key) => <option key={key} value={key}>{concepts[key]}</option>)}</Select>
      <Select aria-label="Sort concepts" value={sort} onChange={(e) => setSort(e.target.value)}><option value="rank">Method ranking</option><option value="name">Name A–Z</option></Select></div>
    {selected.map((key) => {
      const rows = (document.concepts[key] ?? []).filter((entry) => entry.text.toLowerCase().includes(lower))
      if (sort === 'name') rows.sort((a, b) => a.text.localeCompare(b.text))
      const scoreType = key === 'entities' ? 'Occurrence count' : key === 'keybert' ? 'Similarity' : 'TF-IDF weight'
      return <section key={key} className="surface concept-group"><div className="section-heading"><div><h3>{concepts[key]}</h3><p>{scoreType} · rank is specific to this method</p></div><Badge tone={key === method ? 'accent' : 'neutral'}>{rows.length} terms</Badge></div>
        {rows.length ? rows.map((entry) => <details key={entry.text} className="concept-item"><summary><strong>{entry.text}</strong><Badge>{key === 'entities' ? entry.score : entry.score.toFixed(3)}</Badge></summary>
          {entry.sources.map((source, index) => <div className="concept-evidence" key={index}><p>{source.text}</p><SourceButton source={source} onSource={onSource} /></div>)}</details>)
          : <p className="muted">{lower ? 'No terms match your search.' : 'This method found no eligible concepts.'}</p>}</section>
    })}
  </div>
}

function CandidateReview({ document, onSource }: { document: StudyDocument; onSource: JumpToSource }) {
  const [filter, setFilter] = useState('All')
  if (!document.questions.length) return null
  const checks = Object.values(document.verification)
  const verified = checks.filter((row) => row.status === 'Verified').length
  return <details className="surface candidate-review" open={checks.length === 0 || undefined}>
    <summary><span><strong>Question candidates</strong><small>{document.questions.length} generated · {verified} verified · {checks.length - verified} rejected · {document.questions.length - checks.length} pending</small></span></summary>
    {checks.length > 0 && <p className="field-help">Last check used {document.rules.mode === 'exact' ? 'exact match' : 'exact match or token F1 ≥ ' + document.rules.min_f1.toFixed(2)}, with a QA score floor of {document.rules.min_confidence.toFixed(2)}. {Math.round(100 * verified / checks.length)}% of assessed questions passed.</p>}
    <Select value={filter} aria-label="Filter questions by verification" onChange={(e) => setFilter(e.target.value)}><option>All</option><option>Verified</option><option>Rejected</option><option>Pending</option></Select>
    {document.questions.every((item) => filter !== 'All' && (document.verification[item.identity]?.status ?? 'Pending') !== filter) &&
      <p className="muted">There are no {filter.toLowerCase()} candidates.</p>}
    {document.questions.map((item) => {
      const check = document.verification[item.identity]
      const status = check?.status ?? 'Pending'
      if (filter !== 'All' && filter !== status) return null
      return <details className="candidate-item" key={item.identity}><summary><span>{item.text}</span><Badge tone={status === 'Verified' ? 'success' : status === 'Rejected' ? 'error' : 'neutral'}>{status}</Badge></summary>
        <p><strong>Expected answer:</strong> {item.expected}</p><p>{item.passage}</p><SourceButton source={item.source} onSource={onSource} />
        {check && <><p>{check.reason}</p><p>Extracted answer: {check.predicted || '—'} · Token F1 {check.f1.toFixed(2)}{check.confidence !== null && ' · QA score ' + check.confidence.toFixed(2)}</p></>}</details>
    })}
  </details>
}

function RulesFields({ value, change }: { value: Rules; change: (value: Rules) => void }) {
  return <details className="disclosure"><summary>Advanced verification settings</summary><div className="form-stack">
    <label className="field">Match rule<Select value={value.mode} onChange={(e) => change({ ...value, mode: e.target.value as Rules['mode'] })}>
      <option value="exact_or_f1">Exact or token F1</option><option value="exact">Exact match</option></Select></label>
    <label className="field">Minimum token F1 <small>{value.min_f1.toFixed(2)}</small><input type="range" min="0" max="1" step=".05" value={value.min_f1}
      disabled={value.mode === 'exact'} onChange={(e) => change({ ...value, min_f1: Number(e.target.value) })} /></label>
    <label className="field">Minimum QA score <small>{value.min_confidence.toFixed(2)}</small><input type="range" min="0" max="1" step=".05" value={value.min_confidence}
      onChange={(e) => change({ ...value, min_confidence: Number(e.target.value) })} /></label>
    <label className="check-field"><input type="checkbox" checked={value.remove_articles} onChange={(e) => change({ ...value, remove_articles: e.target.checked })} />Ignore English articles</label>
  </div></details>
}

function StudyWorkspace({ document, tab }: { document: StudyDocument; tab: Tab }) {
  const { config, busy, job, run, notify } = useFlow()
  const [sourceOpen, setSourceOpen] = useState(() => window.innerWidth >= 960)
  const [toolsOpen, setToolsOpen] = useState(() => window.innerWidth >= 960)
  const [summary, setSummary] = useState<SummarySettings>(() => {
    const model = (Object.keys(document.summaries).at(-1) ?? 'lead') as SummaryKey
    return document.summaries[model]?.settings ?? { model, k: 3, second_stage: false }
  })
  const [concept, setConcept] = useState<ConceptKey>('lexical')
  const [conceptLimit, setConceptLimit] = useState(10)
  const [question, setQuestion] = useState<QuestionKey>('cloze')
  const [sourceMethod, setSourceMethod] = useState<ConceptKey | ''>('')
  const [questionLimit, setQuestionLimit] = useState(10)
  const [rules, setRules] = useState(document.rules)
  const [pointer, setPointer] = useState(0)
  const [passage, setPassage] = useState('')
  const [error, setError] = useState('')
  const result = document.summaries[summary.model]
  const verified = document.questions.filter((item) => document.verification[item.identity]?.status === 'Verified')
  const deckKey = document.study_revision ?? (verified.map((item) => item.identity).join(',') + JSON.stringify(document.rules))
  const model = (key: string) => config?.models.find((item) => item.key === key)
  const models = Object.entries(document.summaries)
  const thisJob = job?.document_id === document.id ? job : null
  const sourceText = document.units.map((unit) => '[' + unit.reference + ']\n' + unit.text).join('\n\n')
  function changeSummary(next: SummarySettings) {
    const saved = next.model !== summary.model ? document.summaries[next.model]?.settings : null
    setSummary(saved ?? next)
  }
  const goToSource: JumpToSource = (reference, text) => {
    const index = document.units.findIndex((unit) => unit.reference === reference)
    if (index < 0) return
    setSourceOpen(true); setPointer(index); setPassage(text ?? '')
    requestAnimationFrame(() => {
      const panel = window.document.getElementById('source-panel')
      if (window.innerWidth < 960) panel?.scrollIntoView({ block: 'start', behavior: 'instant' })
      panel?.querySelector('mark')?.scrollIntoView({ block: 'nearest', behavior: 'instant' })
    })
  }
  function showTools() {
    setToolsOpen(true)
    requestAnimationFrame(() => {
      if (window.innerWidth < 960) window.document.getElementById('tools-panel')?.scrollIntoView({ block: 'start', behavior: 'instant' })
    })
  }
  async function execute(operation: Job['operation'], settings: unknown, label: string) {
    setError('')
    try {
      await run(() => post<Job>('/documents/' + document.id + '/jobs/' + operation, { [operation]: settings }))
      notify(label)
    } catch (error) { setError(errorMessage(error)); notify(errorMessage(error), true) }
  }
  const generateSummary = () => { void execute('summary', summary, 'Summary saved to your library.') }
  const extractConcepts = () => { void execute('concepts', { method: concept, limit: conceptLimit }, 'Concept extraction complete.') }
  const generateCandidates = () => { void execute('questions', { method: question, limit: questionLimit, source_method: sourceMethod || null }, 'Question generation complete. Review and verify the candidates.') }
  const verifyCandidates = () => { void execute('verify', rules, 'Answer verification complete.') }
  const availableConcepts = Object.entries(document.concepts).filter(([, value]) => value.length > 0)
  const summaryReady = ready(model(summary.model))
  const conceptReady = ready(model(concept))
  const questionsReady = ready(model(question))
  const verifierReady = ready(model('qa'))
  const showModelDetail = (key: string) => {
    const item = model(key)
    return item && !item.ready ? <p className="field-help">{item.detail} <Link to="/settings#models">Model setup</Link></p> : null
  }
  return <div className="page workspace-page">
    <div className="workspace-title"><div className="workspace-doc-title"><FileIcon type={document.file_type} /><div><h1>{document.name}</h1>
      <p>{document.file_type} · {formattedNumber(document.word_count)} words · {document.units.length} readable source {document.units.length === 1 ? 'unit' : 'units'}{document.sample && ' · Sample notes'}</p></div></div>
      <div className="panel-toggles"><Button size="small" aria-controls="source-panel" aria-expanded={sourceOpen} onClick={() => setSourceOpen(!sourceOpen)}><PanelLeft size={17} aria-hidden />Source</Button>
        <Button size="small" aria-controls="tools-panel" aria-expanded={toolsOpen} onClick={() => setToolsOpen(!toolsOpen)}><PanelRight size={17} aria-hidden />Study tools</Button></div></div>
    <div className="workspace-tabs" aria-label="Study content">{tabs.map(({ key, icon: Icon }) =>
      <Link className={cn('workspace-tab', key === tab && 'tab-active')} key={key} aria-current={key === tab ? 'page' : undefined}
        to={'/study/' + document.id + '/' + key} onClick={() => setError('')}><Icon size={17} aria-hidden />{tabNames[key]}</Link>)}</div>
    <div className={cn('workspace-columns', sourceOpen && 'has-source', toolsOpen && 'has-tools')}>
      {sourceOpen && <SourcePanel document={document} pointer={pointer} passage={passage} move={(index) => {
        setPointer(index); setPassage('')
      }} />}
      <section className="workspace-middle" aria-label={tabNames[tab]}>
        {thisJob && <div className="workspace-inline-progress"><ProcessingIndicator job={thisJob} /></div>}
        {error && <ErrorState>{error}</ErrorState>}
        {tab === 'summary' && <>{models.length > 0 && <div className="saved-summaries"><span>Saved summaries</span>
          {models.map(([key]) => <Button key={key} size="small" aria-pressed={summary.model === key}
            onClick={() => changeSummary({ ...summary, model: key as SummaryKey })}>{summaries[key as SummaryKey]}</Button>)}</div>}
          {result ? <><SummaryViewer result={result} name={document.name} onSource={goToSource} />
            <div className="summary-actions"><Button disabled={busy} onClick={generateSummary}><RefreshCw size={16} aria-hidden />Regenerate summary</Button>
              <Link className="button button-secondary" to={'/study/' + document.id + '/flashcards'}><Layers3 size={16} aria-hidden />Generate flashcards</Link>
              <Link className="button button-secondary" to={'/study/' + document.id + '/quiz'}><ClipboardCheck size={16} aria-hidden />Open practice quiz</Link></div></>
            : <div className="surface"><EmptyState icon={BookOpen} title="Create a summary"
              detail={'Generate a study summary with ' + summaries[summary.model] + ' and follow references back to the source.'}
              action={<div className="inline-actions"><Button variant="primary" disabled={busy || !summaryReady} onClick={generateSummary}><Sparkles size={17} aria-hidden />Generate summary</Button><Button onClick={showTools}>Choose a model</Button></div>} /></div>}</>}
        {tab === 'concepts' && <ConceptsView document={document} method={concept} onSource={goToSource} run={extractConcepts} busy={busy || !conceptReady} showTools={showTools} />}
        {(tab === 'flashcards' || tab === 'quiz') && <>{verified.length > 0
          ? tab === 'flashcards'
            ? <Flashcards key={deckKey} cards={verified} documentId={document.id} signature={deckKey} onSource={goToSource} />
            : <Quiz key={deckKey} cards={verified} documentId={document.id} signature={deckKey} rules={document.rules} onSource={goToSource} />
          : <div className="surface"><EmptyState icon={tab === 'quiz' ? ClipboardCheck : Layers3}
            title={tab === 'quiz' ? 'Prepare your practice questions' : 'Create verified flashcards'}
            detail={document.questions.length ? 'Run the independent answer check to make eligible questions available for study.'
              : 'Generate question candidates from the document, then verify their answers against the original source.'}
            action={<div className="inline-actions">{document.questions.length
              ? <Button variant="primary" disabled={busy || !verifierReady} onClick={verifyCandidates}><ShieldCheck size={17} aria-hidden />Verify answers</Button>
              : <Button variant="primary" disabled={busy || !questionsReady} onClick={generateCandidates}><Sparkles size={17} aria-hidden />Generate candidates</Button>}
              <Button onClick={showTools}>Study settings</Button></div>} /></div>}
          <CandidateReview document={document} onSource={goToSource} /></>}
      </section>
      {toolsOpen && <aside className="workspace-panel tools-panel" id="tools-panel" aria-label="Study tools">
        <div className="panel-heading"><div><Sparkles size={17} aria-hidden /><h2>Study tools</h2></div></div>
        <div className="panel-body">
          {tab === 'summary' && <><SummaryControls value={summary} change={changeSummary} prefix="workspace" />
            <Button className="full-button" variant="primary" disabled={busy || !summaryReady} onClick={generateSummary}><Sparkles size={16} aria-hidden />{result ? 'Regenerate summary' : 'Generate summary'}</Button></>}
          {tab === 'concepts' && <><label className="field">Extraction method<Select value={concept} onChange={(e) => setConcept(e.target.value as ConceptKey)}>
            {Object.entries(concepts).map(([key, label]) => <option key={key} value={key}>{label}{model(key) && !model(key)?.ready && ' · ' + model(key)?.status}</option>)}</Select></label>
            {showModelDetail(concept)}<label className="field">Maximum concepts<Select value={conceptLimit} onChange={(e) => setConceptLimit(Number(e.target.value))}>
              {[5, 10, 15, 20, 30].map((value) => <option key={value}>{value}</option>)}</Select></label>
            <Button className="full-button" variant="primary" disabled={busy || !conceptReady} onClick={extractConcepts}><Sparkles size={16} aria-hidden />Extract concepts</Button></>}
          {(tab === 'flashcards' || tab === 'quiz') && <>
            <label className="field">Question generation<Select value={question} onChange={(e) => setQuestion(e.target.value as QuestionKey)}>{Object.entries(questionMethods).map(([key, value]) =>
              <option value={key} key={key}>{value}{model(key) && !model(key)?.ready && ' · ' + model(key)?.status}</option>)}</Select></label>{showModelDetail(question)}
            <label className="field">Concept candidates<Select value={sourceMethod} onChange={(e) => setSourceMethod(e.target.value as ConceptKey | '')}>
              <option value="">Extract TF-IDF keyphrases</option>{availableConcepts.map(([key]) => <option key={key} value={key}>{concepts[key as ConceptKey]}</option>)}</Select></label>
            <label className="field">Maximum questions<input type="number" min={1} max={30} value={questionLimit} onChange={(e) => {
              const value = Number(e.target.value); if (value >= 1 && value <= 30) setQuestionLimit(value)
            }} /></label>
            <Button className="full-button" variant={document.questions.length ? 'secondary' : 'primary'} disabled={busy || !questionsReady} onClick={generateCandidates}><Sparkles size={16} aria-hidden />{document.questions.length ? 'Regenerate candidates' : 'Generate candidates'}</Button>
            <div className="tool-divider" /><RulesFields value={rules} change={setRules} />{showModelDetail('qa')}
            <Button className="full-button" variant="primary" disabled={busy || !document.questions.length || !verifierReady} onClick={verifyCandidates}><ShieldCheck size={17} aria-hidden />Verify answers</Button></>}
          {thisJob && <ProcessingIndicator job={thisJob} />}
          <div className="tool-divider" /><h3 className="panel-subheading">Export</h3>
          <button className="text-button" onClick={() => saveText(sourceText, 'extracted-text.txt')}><Download size={15} aria-hidden />Extracted source</button>
          {result && <button className="text-button" onClick={() => saveText(result.text, 'summary.txt')}><Download size={15} aria-hidden />Summary</button>}
          {verified.length > 0 && <button className="text-button" onClick={() => saveText(JSON.stringify(verified.map((question) => ({
            ...question, verification: document.verification[question.identity],
          })), null, 2), 'verified-flashcards.json', 'application/json')}><Download size={15} aria-hidden />Verified flashcards</button>}
        </div>
      </aside>}
    </div>
  </div>
}

export function WorkspaceRoute() {
  const { id, tab = 'summary' } = useParams()
  const { revision, setActive } = useFlow()
  const data = useLoad<StudyDocument>(id ? '/documents/' + id : null, revision)
  const documentId = data.value?.id
  useEffect(() => { if (documentId) setActive(documentId) }, [documentId, setActive])
  if (!Object.hasOwn(tabNames, tab)) return <Navigate to={'/study/' + id + '/summary'} replace />
  if (data.loading) return <div className="page"><Loading label="Opening study workspace…" /></div>
  if (!data.value) return <div className="page"><ErrorState>{data.error ?? 'This document is unavailable.'}</ErrorState>
    <Link className="button button-secondary mt-4" to="/library">Open My Library</Link></div>
  return <StudyWorkspace key={data.value.id} document={data.value} tab={tab as Tab} />
}

export function ChooseMaterial() {
  const { tab = 'summary' } = useParams()
  const { documents, active, libraryLoading, libraryError, refresh } = useFlow()
  if (!Object.hasOwn(tabNames, tab)) return <Navigate to="/" replace />
  if (documents.some((item) => item.id === active)) return <Navigate to={'/study/' + active + '/' + tab} replace />
  return <div className="page"><div className="page-heading"><div><h1>{tabNames[tab as Tab]}</h1><p>Open a processed document to use this study tool.</p></div></div>
    {libraryError ? <ErrorState>{libraryError} <button className="text-button" onClick={refresh}>Retry</button></ErrorState> : libraryLoading ? <Loading />
      : documents.length > 0 ? <div className="surface choose-docs">{documents.map((item) => <Link className="recent-item" key={item.id} to={'/study/' + item.id + '/' + tab}>
        <FileIcon type={item.file_type} /><div><strong>{item.name}</strong><span>{item.counts.verified} verified flashcards</span></div><ChevronRight size={17} aria-hidden /></Link>)}</div>
      : <div className="surface"><EmptyState icon={FileText} title="Open a study material" detail="Upload a document or try the included sample notes."
        action={<Link className="button button-primary" to="/new">Start a study session</Link>} /></div>}
  </div>
}
