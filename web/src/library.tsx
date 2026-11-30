import { BookOpen, ChartNoAxesCombined, Check, ChevronRight, ClipboardCheck, CloudUpload, FileText, Files, FlaskConical, Grid2X2, Layers3, List, Pencil, Plus, Sparkles, Trash2, Upload, X } from 'lucide-react'
import { useRef, useState } from 'react'
import { Link, useLocation, useNavigate } from 'react-router-dom'
import { api, errorMessage, formatBytes, formattedNumber, post, readableDate, uploadFile } from './client'
import { clearStudySessions, useFlow, useLocal } from './state'
import { summaries, type DocumentCardData, type Job, type StudyDocument, type SummarySettings } from './types'
import { Badge, Button, cn, ConfirmDialog, EmptyState, ErrorState, FileIcon, IconButton, Loading, PageHeading, ProcessingIndicator, Progress, SearchField, Select } from './ui'

const fileTypes = ['PDF', 'PPTX', 'TXT'] as const
const libraryPath = '/library'

export function Dropzone({ onChange, compact = false, disabled = false }: { onChange: (file: File) => void; compact?: boolean; disabled?: boolean }) {
  const [dragging, setDragging] = useState(false)
  const [error, setError] = useState('')
  const field = useRef<HTMLInputElement>(null)
  function accept(file?: File) {
    if (!file || disabled) return
    if (!/\.(pdf|pptx|txt)$/i.test(file.name)) {
      setError('Choose a PDF, PPTX, or TXT file.')
    } else if (!file.size || file.size > 25 * 1024 * 1024) {
      setError('Choose a nonempty file up to 25 MB.')
    } else {
      setError('')
      onChange(file)
    }
  }
  return <div className={cn('dropzone-wrap', compact && 'dropzone-compact')}>
    <div className={cn('dropzone', dragging && 'dropzone-active')} onDragOver={(event) => {
      event.preventDefault()
      if (!disabled) { event.dataTransfer.dropEffect = 'copy'; setDragging(true) }
    }} onDragLeave={(event) => {
      if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false)
    }} onDrop={(event) => {
      event.preventDefault(); setDragging(false)
      if (event.dataTransfer.files.length > 1) setError('Upload one document at a time.')
      else accept(event.dataTransfer.files[0])
    }}>
      <span className="upload-icon"><CloudUpload size={25} strokeWidth={1.7} aria-hidden /></span>
      <strong>Drag and drop your file here</strong>
      <p>One document · up to 25 MB</p>
      <input ref={field} className="sr-only" tabIndex={-1} aria-label="Choose study material" type="file" accept=".pdf,.pptx,.txt" disabled={disabled} onChange={(event) => {
        accept(event.target.files?.[0]); event.target.value = ''
      }} />
      <Button onClick={() => field.current?.click()} disabled={disabled}><Upload size={15} aria-hidden />Browse files</Button>
      <div className="file-type-row">{fileTypes.map((type) => <span key={type}><FileIcon type={type} />{type}</span>)}</div>
    </div>{error && <ErrorState>{error}</ErrorState>}
  </div>
}

const quickActions = [
  { title: 'Summarize a document', description: 'Find the ideas that matter.', path: '/tools/summary', icon: BookOpen, color: 'violet' },
  { title: 'Generate flashcards', description: 'Make key ideas stick.', path: '/tools/flashcards', icon: Layers3, color: 'blue' },
  { title: 'Take a practice quiz', description: 'Test what you remember.', path: '/tools/quiz', icon: ClipboardCheck, color: 'green' },
  { title: 'Compare NLP models', description: 'Explore the research results.', path: '/research/comparison', icon: ChartNoAxesCombined, color: 'amber' },
]

function HeroArt() {
  return <div className="hero-art" aria-hidden><div className="art-orbit" /><div className="art-sheet art-behind"><FileText size={40} strokeWidth={1.2} /></div>
    <div className="art-sheet art-front"><div className="art-book"><BookOpen size={23} strokeWidth={1.7} /></div><i /><i /><i />
      <div className="art-bottom"><span /><span /><span /></div></div>
    <div className="art-label"><Sparkles size={20} strokeWidth={1.7} /></div></div>
}

export function Home() {
  const { documents, libraryError, libraryLoading, refresh, active } = useFlow()
  const navigate = useNavigate()
  const recent = [...documents].sort((a, b) => b.created_at.localeCompare(a.created_at)).slice(0, 3)
  const totals = documents.reduce((sum, document) => ({
    summaries: sum.summaries + document.counts.summaries,
    verified: sum.verified + document.counts.verified,
    sessions: sum.sessions + document.counts.flashcard_sessions + document.counts.quiz_sessions,
  }), { summaries: 0, verified: 0, sessions: 0 })
  return <div className="page home-page">
    <section className="home-hero">
      <div className="hero-copy"><p className="hero-tagline"><span><Sparkles size={15} aria-hidden /></span>Understand more. Study smarter.</p>
        <h1>Ready to study<br className="hero-break" /> something new?</h1>
        <p className="hero-description">Turn your lecture notes into summaries, flashcards, and practice questions.</p>
        <div className="hero-actions"><Link className="button button-primary" to="/new"><Upload size={16} aria-hidden />Upload Study Material</Link>
          <Link className="button button-secondary" to={libraryPath}><Files size={16} aria-hidden />Open My Library</Link></div></div>
      <HeroArt />
    </section>
    <div className="home-columns">
      <section className="surface home-panel"><div className="section-heading"><div><h2>Upload study material</h2><p>Start with notes, a slide deck, or a reading.</p></div></div>
        <Dropzone compact onChange={(file) => navigate('/new', { state: { file } })} />
        <Link className="text-button sample-link" to="/new" state={{ sample: true }}><FileText size={16} aria-hidden />Try the sample notes</Link></section>
      <section className="surface home-panel"><div className="section-heading"><div><h2>Recent materials</h2><p>Pick up where you left off.</p></div><Link className="text-button" to={libraryPath}>View library<ChevronRight size={15} aria-hidden /></Link></div>
        {libraryError ? <ErrorState>{libraryError} <button className="text-button" onClick={refresh}>Retry</button></ErrorState>
          : libraryLoading ? <Loading label="Loading your library…" /> : recent.length > 0
            ? <div className="recent-list">{recent.map((item) => <Link key={item.id} className="recent-item" to={'/study/' + item.id}>
              <FileIcon type={item.file_type} /><div><strong>{item.name}</strong><span>{item.file_type} · {readableDate(item.created_at)}</span>
                <span>{item.counts.summaries} {item.counts.summaries === 1 ? 'summary' : 'summaries'} · {item.counts.verified} verified flashcards</span></div>
              <ChevronRight size={17} aria-label="Continue studying" /></Link>)}</div>
            : <EmptyState title="Your library is empty" detail="Processed materials and their study content will appear here." />}
      </section>
    </div>
    <section><div className="section-heading"><div><h2>Quick actions</h2><p>Go straight to the study tool you need.</p></div></div>
      <div className="quick-grid">{quickActions.map(({ title, description, path, icon: Icon, color }) => <Link key={path} className="surface quick-card"
        to={path.startsWith('/tools/') && documents.some((item) => item.id === active) ? '/study/' + active + '/' + path.split('/').at(-1) : path}>
        <span className={cn('quick-icon', color)}><Icon size={21} strokeWidth={1.75} aria-hidden /></span><strong>{title}</strong><p>{description}</p>
        <ChevronRight size={17} className="quick-chevron" aria-hidden /></Link>)}</div>
    </section>
    {documents.length > 0 && <section><div className="section-heading"><div><h2>Study activity</h2><p>From this library and completed sessions.</p></div></div>
      <div className="activity-grid">{[
        ['Materials', documents.length], ['Summaries', totals.summaries], ['Verified flashcards', totals.verified], ['Completed sessions', totals.sessions],
      ].map(([label, value]) => <div key={label} className="surface activity-card"><strong>{formattedNumber(Number(value))}</strong><span>{label}</span></div>)}</div>
    </section>}
  </div>
}

function LibraryCard({ item, onRename, onDelete }: { item: DocumentCardData; onRename: () => void; onDelete: () => void }) {
  return <article className="surface document-card">
    <div className="document-card-title"><FileIcon type={item.file_type} /><div><Link to={'/study/' + item.id}>{item.name}</Link>
      <p>{item.file_type} · {readableDate(item.created_at)}</p></div></div>
    <div className="document-card-content"><div><BookOpen size={15} aria-hidden />{item.counts.summaries ? item.summary_models.map((key) => summaries[key]).join(', ') : 'No summaries yet'}</div>
      <div><Layers3 size={15} aria-hidden />{item.counts.verified} verified flashcards</div>
      <div><ClipboardCheck size={15} aria-hidden />{item.counts.verified ? 'Quiz available' : 'Quiz unavailable'}</div></div>
    <div className="document-card-footer"><Link className="button button-secondary button-small" to={'/study/' + item.id}>Continue studying</Link>
      <div><IconButton icon={Pencil} label={'Rename ' + item.name} onClick={onRename} /><IconButton icon={Trash2} label={'Delete ' + item.name} onClick={onDelete} /></div></div>
  </article>
}

export function LibraryPage() {
  const { documents, libraryLoading, libraryError, refresh, active, setActive, notify } = useFlow()
  const [query, setQuery] = useState('')
  const [sort, setSort] = useState('recent')
  const [type, setType] = useState('')
  const [view, setView] = useLocal<'grid' | 'list'>('libraryView', 'grid')
  const [target, setTarget] = useState<{ item: DocumentCardData; action: 'rename' | 'delete' } | null>(null)
  const [name, setName] = useState('')
  const [error, setError] = useState('')
  const [saving, setSaving] = useState(false)
  const filtered = documents.filter((item) => (!type || type === item.file_type) && (item.name + ' ' + item.filename).toLowerCase().includes(query.trim().toLowerCase()))
    .sort((a, b) => sort === 'name' ? a.name.localeCompare(b.name) : sort === 'oldest' ? a.created_at.localeCompare(b.created_at) : b.created_at.localeCompare(a.created_at))
  async function mutate() {
    if (!target || saving) return
    if (target.action === 'rename' && !name.trim()) { setError('Enter a name for this material.'); return }
    setSaving(true); setError('')
    try {
      if (target.action === 'delete') {
        await api('/documents/' + target.item.id, { method: 'DELETE' })
        clearStudySessions(target.item.id)
        if (active === target.item.id) setActive('')
      } else await api('/documents/' + target.item.id, { method: 'PATCH', body: JSON.stringify({ name }) })
      notify(target.action === 'delete' ? 'Material deleted from your library.' : 'Material renamed.')
      refresh(); setTarget(null)
    } catch (error) { setError(errorMessage(error)) }
    finally { setSaving(false) }
  }
  return <div className="page">
    <PageHeading title="My Library" description="Open, organize, and return to your processed study materials."
      action={<Link className="button button-primary" to="/new"><Plus size={16} aria-hidden />New Study Session</Link>} />
    <div className="filter-bar"><SearchField value={query} onChange={setQuery} placeholder="Search materials" />
      <Select aria-label="Filter by file type" value={type} onChange={(e) => setType(e.target.value)}><option value="">All file types</option>{fileTypes.map((type) => <option key={type}>{type}</option>)}</Select>
      <Select aria-label="Sort materials" value={sort} onChange={(e) => setSort(e.target.value)}><option value="recent">Newest first</option><option value="oldest">Oldest first</option><option value="name">Name A–Z</option></Select>
      <div className="view-toggle"><IconButton icon={Grid2X2} label="Grid view" aria-pressed={view === 'grid'} onClick={() => setView('grid')} /><IconButton icon={List} label="List view" aria-pressed={view === 'list'} onClick={() => setView('list')} /></div></div>
    {libraryError ? <ErrorState>{libraryError} <button className="text-button" onClick={refresh}>Retry</button></ErrorState>
      : libraryLoading ? <Loading label="Loading your library…" />
      : filtered.length > 0 ? <div className={cn('library-grid', view === 'list' && 'library-list')}>{filtered.map((item) => <LibraryCard item={item} key={item.id}
        onRename={() => {setTarget({ item, action: 'rename' }); setName(item.name); setError('')}}
        onDelete={() => {setTarget({ item, action: 'delete' }); setError('')}} />)}</div>
      : <div className="surface"><EmptyState icon={Files} title={documents.length ? 'No matching materials' : 'Your library is empty'}
        detail={documents.length ? 'Try another search or file type.' : 'Upload your first document to create a study workspace.'}
        action={documents.length ? <Button onClick={() => { setQuery(''); setType('') }}>Clear filters</Button> : <Link className="button button-primary" to="/new"><Upload size={15} aria-hidden />Upload Study Material</Link>} /></div>}
    <ConfirmDialog open={Boolean(target)} onOpenChange={(open) => { if (!open && !saving) setTarget(null) }}
      title={target?.action === 'rename' ? 'Rename material' : 'Delete study material?'}
      description={target?.action === 'rename' ? 'The new name appears in your library and study workspace.'
        : 'This permanently removes the extracted text, summaries, concepts, flashcards, and practice activity from the library.'}
      confirm={target?.action === 'rename' ? 'Save name' : 'Delete material'} danger={target?.action === 'delete'} busy={saving} onConfirm={mutate}>
      {target?.action === 'rename' && <label className="field">Material name<input value={name} onChange={(e) => setName(e.target.value)} maxLength={200}
        onKeyDown={(event) => { if (event.key === 'Enter') { event.preventDefault(); void mutate() } }} /></label>}
      {error && <ErrorState>{error}</ErrorState>}
    </ConfirmDialog>
  </div>
}

const steps = ['Upload document', 'Configure summary', 'Process document', 'Open workspace']
type UploadSelection = { file?: File; sample?: boolean }

export function SummaryControls({ value, change, prefix }: { value: SummarySettings; change: (value: SummarySettings) => void; prefix: string }) {
  const { config } = useFlow()
  const available = config?.models.find((model) => model.key === value.model)
  const extractive = value.model === 'lead' || value.model === 'textrank'
  return <div className="form-stack">
    <label className="field" htmlFor={prefix + '-model'}>Summarization model<Select id={prefix + '-model'} value={value.model} onChange={(e) =>
      change({ ...value, model: e.target.value as SummarySettings['model'] })}>
      {Object.entries(summaries).map(([key, label]) => {
        const model = config?.models.find((item) => item.key === key)
        return <option key={key} value={key}>{label}{model && !model.ready ? ' · ' + model.status : ''}</option>
      })}</Select></label>
    {available && !available.ready && <p className="field-help">{available.detail} <Link to="/settings#models">Model setup</Link></p>}
    {extractive ? <label className="field" htmlFor={prefix + '-length'}>Summary length<Select id={prefix + '-length'}
      value={value.k} onChange={(e) => change({ ...value, k: Number(e.target.value) })}>
      <option value={1}>Short · 1 sentence</option><option value={3}>Medium · 3 sentences</option><option value={7}>Detailed · 7 sentences</option>
      {![1, 3, 7].includes(value.k) && <option value={value.k}>Custom · {value.k} sentences</option>}
    </Select><small>{value.model === 'lead' ? 'Per readable page, slide, or paragraph.' : 'Across the whole document.'}</small></label>
      : <p className="field-help">The model uses its checkpoint’s token budget for each chunk.</p>}
    <details className="disclosure"><summary>Advanced model settings</summary>
      {extractive ? <label className="field">Sentence count<input type="number" min={1} max={20} value={value.k}
        onChange={(e) => { const count = Number(e.target.value); if (count >= 1 && count <= 20) change({ ...value, k: count }) }} /></label>
        : <label className="check-field"><input type="checkbox" checked={value.second_stage} onChange={(e) => change({ ...value, second_stage: e.target.checked })} />Condense the combined draft when it fits the model</label>}
    </details>
  </div>
}

export function NewSession() {
  const location = useLocation()
  const navigate = useNavigate()
  const initial = (location.state ?? {}) as UploadSelection
  const [selection, setSelection] = useState<UploadSelection>(initial)
  const [step, setStep] = useState(1)
  const [summary, setSummary] = useState<SummarySettings>({ model: 'lead', k: 3, second_stage: false })
  const [generate, setGenerate] = useState(true)
  const [error, setError] = useState('')
  const [fraction, setFraction] = useState(0)
  const [preview, setPreview] = useState<StudyDocument | null>(null)
  const [previewUnit, setPreviewUnit] = useState(0)
  const { job, busy, run, config } = useFlow()
  const sample = selection.sample
  const file = selection.file
  const filename = sample ? 'Machine learning sample notes' : file?.name
  const type = (file?.name.split('.').at(-1)?.toUpperCase() ?? 'TXT') as typeof fileTypes[number]
  const model = config?.models.find((item) => item.key === summary.model)
  function choose(value: UploadSelection) { setSelection(value); setError(''); }
  async function process() {
    if (!filename) return
    setError(''); setStep(3); setFraction(0)
    const settings = generate ? summary : null
    try {
      const result = await run(() => sample ? post<Job>('/documents/sample', { summary: settings })
        : uploadFile(file!, settings, setFraction))
      setPreview(await api<StudyDocument>('/documents/' + result.document_id))
      setStep(4)
    } catch (err) { setError(errorMessage(err)); setStep(2) }
  }
  return <div className="page upload-page">
    <PageHeading title="New Study Session" description="Bring in a document and set up your study workspace." />
    <ol className="stepper" aria-label="Upload steps">{steps.map((text, i) => <li key={text} aria-current={step === i + 1 ? 'step' : undefined}
      className={cn(step >= i + 1 && 'step-current', step > i + 1 && 'step-done')}><span>{step > i + 1 ? <Check size={16} aria-label="Completed" /> : i + 1}</span>{text}</li>)}</ol>
    <section className="surface wizard-panel">
      {error && <ErrorState>{error}</ErrorState>}
      {step === 1 && <><div className="section-heading"><div><h2>Choose your source</h2><p>Upload academic notes, slides, or a reading.</p></div></div>
        {filename ? <div className="selected-file"><FileIcon type={type} /><div><strong>{filename}</strong><span>{type}{file && ' · ' + formatBytes(file.size)}</span></div>
          <IconButton icon={X} label="Remove selected file" onClick={() => choose({})} /></div>
          : <Dropzone disabled={busy} onChange={(file) => choose({ file })} />}
        <div className="wizard-actions"><Button onClick={() => filename ? choose({}) : choose({ sample: true })}>{filename ? 'Replace file' : 'Use sample notes'}</Button>
          <Button variant="primary" disabled={!filename || busy} onClick={() => setStep(2)}>Continue to settings<ChevronRight size={17} aria-hidden /></Button></div></>}
      {step === 2 && <><div className="section-heading"><div><h2>Configure summarization</h2><p>{filename}</p></div></div>
        <label className="check-field"><input type="checkbox" checked={generate} onChange={(e) => setGenerate(e.target.checked)} />Generate a summary during processing</label>
        {generate && <SummaryControls value={summary} change={setSummary} prefix="upload" />}
        <div className="wizard-actions"><Button onClick={() => { setError(''); setStep(1) }}>Back</Button>
          <Button variant="primary" disabled={busy || Boolean(generate && model && !model.ready)} onClick={process}><Sparkles size={16} aria-hidden />Process document</Button></div></>}
      {step === 3 && <><h2>Processing your document</h2><p className="muted">{filename}</p>
        {job ? <ProcessingIndicator job={job} /> : <div className="processing" role="status"><strong>{sample ? 'Preparing sample notes' : 'Reading and sending the document to the study server'}</strong>
          {sample ? <div className="processing-unknown" /> : <Progress value={fraction} label="File upload progress" />}</div>}</>}
      {step === 4 && preview && <><div className="section-heading"><div><h2>Document preview</h2><p>{preview.name}</p></div><Badge tone="success">Processed</Badge></div>
        <dl className="preview-facts"><div><dt>File</dt><dd>{preview.file_type} · {formatBytes(preview.file_size)}</dd></div>
          <div><dt>{preview.file_type === 'PDF' ? 'Pages' : preview.file_type === 'PPTX' ? 'Slides' : 'Paragraphs'}</dt><dd>{preview.source_count}</dd></div>
          <div><dt>Extracted words</dt><dd>{formattedNumber(preview.word_count)}</dd></div><div><dt>Extraction time</dt><dd>{preview.seconds.toFixed(2)} s</dd></div></dl>
        <label className="field">Preview source<Select value={previewUnit} onChange={(e) => setPreviewUnit(Number(e.target.value))}>
          {preview.units.map((unit, i) => <option key={unit.reference} value={i}>{unit.reference}</option>)}</Select></label>
        <div className="source-preview">{preview.units[previewUnit]?.text}</div>
        {preview.warnings.length > 0 && <div className="notice notice-warning"><div><strong>Extraction warnings</strong><ul>{preview.warnings.map((warning) => <li key={warning}>{warning}</li>)}</ul></div></div>}
        <div className="wizard-actions"><Link className="button button-secondary" to="/library">My Library</Link>
          <Button variant="primary" onClick={() => navigate('/study/' + preview.id)}><BookOpen size={17} aria-hidden />Open study workspace</Button></div></>}
    </section>
    {config && <p className="local-note"><FlaskConical size={16} aria-hidden />{config.hosted
      ? 'Files are sent to this deployment’s study server. Extracted text and generated material are visible to people with access to this shared library.'
      : 'Files are processed on this computer. Extracted text and generated material are saved in your local library.'}</p>}
  </div>
}
