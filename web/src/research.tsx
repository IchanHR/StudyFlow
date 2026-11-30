import { BarChart3, BookOpen, ChevronLeft, ChevronRight, Download, FileChartColumn, FlaskConical, ShieldCheck, Upload } from 'lucide-react'
import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, errorMessage, readableDate, saveText } from './client'
import { useFlow, useLoad } from './state'
import { summaries, type Metric, type ResearchOutput, type ResearchRun, type Row, type StudyDocument, type Task } from './types'
import { Badge, Button, EmptyState, ErrorState, Loading, PageHeading, Select } from './ui'
import { SummaryViewer } from './workspace'

const taskNames = { summary: 'Summarization', concept: 'Concept extraction', question: 'Question generation' }
const datasetNames: Record<string, string> = { arxiv: 'arXiv', openstax: 'OpenStax', squad: 'SQuAD', team: 'Team materials' }
const names: Record<string, string> = {
  examples: 'Examples', rouge1: 'ROUGE-1', rouge2: 'ROUGE-2', rougeL: 'ROUGE-L', bertscore_f1: 'BERTScore F1', bleu4: 'BLEU-4',
  precision: 'Precision', recall: 'Recall', f1: 'F1 score', answerability_rate: 'Answerability',
  verified: 'Verified', rejected: 'Rejected', seconds: 'Runtime (s)', cpu_rss_mib: 'CPU memory (MiB)', cuda_peak_mib: 'CUDA peak (MiB)',
  model: 'Model', task: 'Task', verification_status: 'Verification status', rated_items: 'Rated items', ratings: 'Ratings',
  usefulness_at_least_4: 'Usefulness ≥ 4', faithfulness: 'Faithfulness', coverage: 'Coverage', readability: 'Readability',
  fluency: 'Fluency', answerability: 'Answerability rating', usefulness: 'Usefulness',
}
const taskFields: Record<Task, string[]> = {
  summary: ['rouge1', 'rouge2', 'rougeL', 'bertscore_f1', 'seconds', 'cpu_rss_mib', 'cuda_peak_mib'],
  concept: ['precision', 'recall', 'f1', 'seconds', 'cpu_rss_mib'],
  question: ['bleu4', 'rougeL', 'bertscore_f1', 'answerability_rate', 'verified', 'rejected', 'seconds', 'cpu_rss_mib', 'cuda_peak_mib'],
}
const defaultField = { summary: 'rougeL', concept: 'f1', question: 'bleu4' }
const modelName = (name: string) => name.replace(' · academic', '').replace(' · answer-aware', '').replace('Zero-shot instruction model', 'Zero-shot LLM')

function valueText(field: string, value: Row[string]) {
  if (value === undefined || value === null || value === '') return '—'
  if (field === 'task' && Object.hasOwn(taskNames, value)) return taskNames[value as Task]
  if (field === 'model' && typeof value === 'string') return modelName(value)
  const numeric = typeof value === 'number' ? value :
    ['usefulness_at_least_4', 'faithfulness', 'coverage', 'readability', 'fluency', 'answerability', 'usefulness'].includes(field) ? Number(value) : null
  if (numeric === null) return value
  if (field === 'answerability_rate' || field === 'usefulness_at_least_4') return (numeric * 100).toFixed(1) + '%'
  if (['examples', 'rated_items', 'ratings', 'verified', 'rejected'].includes(field)) return numeric.toLocaleString()
  if (field.endsWith('_mib') || field === 'bleu4') return numeric.toFixed(2)
  return numeric.toFixed(3)
}

export function DataTable({ rows, fields, label }: { rows: Row[]; fields: string[]; label: string }) {
  return <div className="table-wrap" tabIndex={0} role="region" aria-label={label}><table className="data-table">
    <thead><tr>{fields.map((key) => <th scope="col" key={key}>{names[key] ?? key}</th>)}</tr></thead>
    <tbody>{rows.map((row, index) => <tr key={index}>{fields.map((key, position) => position === 0
      ? <th scope="row" key={key}>{valueText(key, row[key])}</th>
      : <td key={key}>{valueText(key, row[key])}</td>)}</tr>)}</tbody>
  </table></div>
}

function EvaluationChart({ rows, field }: { rows: Metric[]; field: string }) {
  const points = rows.filter((row) => typeof row[field] === 'number').map((row) => ({ name: modelName(row.model), value: row[field] as number }))
  if (!points.length) return null
  const range = ['rouge1', 'rouge2', 'rougeL', 'bertscore_f1', 'precision', 'recall', 'f1', 'answerability_rate'].includes(field) ? [0, 1] as const
    : field === 'bleu4' ? [0, 100] as const : [0, 'auto'] as const
  const nameWidth = window.innerWidth < 600 ? 96 : 156
  return <div className="chart" style={{ height: Math.max(180, 62 + points.length * 45) }}>
    <ResponsiveContainer>
      <BarChart data={points} layout="vertical" margin={{ top: 8, right: 16, bottom: 8, left: 0 }} accessibilityLayer>
        <CartesianGrid horizontal={false} stroke="var(--border)" strokeDasharray="4 4" />
        <XAxis type="number" domain={[...range]} stroke="var(--muted)" tick={{ fontSize: 12 }} axisLine={false} tickLine={false}
          tickFormatter={field === 'answerability_rate' ? (value) => Math.round(value * 100) + '%' : undefined}
          label={{ value: names[field], position: 'insideBottom', offset: -5, fill: 'var(--muted)', fontSize: 12 }} />
        <YAxis type="category" dataKey="name" width={nameWidth} stroke="var(--muted)" tick={{ fontSize: 12 }} axisLine={false} tickLine={false}
          tickFormatter={(value) => nameWidth === 96 && value.length > 14 ? value.slice(0, 12) + '…' : value} />
        <Tooltip cursor={{ fill: 'var(--surface-subtle)' }} contentStyle={{ background: 'var(--surface)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text)' }}
          labelStyle={{ color: 'var(--text)' }} itemStyle={{ color: 'var(--accent-ink)' }}
          formatter={(value) => [valueText(field, Number(value)), names[field]]} />
        <Bar dataKey="value" name={names[field]} fill="var(--accent)" radius={[0, 5, 5, 0]} barSize={20} isAnimationActive={false} />
      </BarChart>
    </ResponsiveContainer>
  </div>
}

function Outputs({ path, rows, dataset, task }: { path: string; rows: Metric[]; dataset: string; task: Task }) {
  const [model, setModel] = useState(rows[0].model)
  const [offset, setOffset] = useState(0)
  const [selected, setSelected] = useState<number | null>(null)
  const filter = new URLSearchParams({ dataset, task, model, offset: String(offset) })
  const list = useLoad<{ total: number; rows: { index: number; id: string; preview: string }[] }>(path + '/outputs?' + filter)
  const current = selected ?? list.value?.rows[0]?.index
  const output = useLoad<ResearchOutput>(current === undefined ? null : path + '/outputs/' + current)
  return <section className="surface research-panel">
    <div className="section-heading"><div><h2>Inspect measured outputs</h2><p>Read a result alongside its reference and source material.</p></div></div>
    <div className="filter-bar"><Select aria-label="Output model" value={model} onChange={(e) => { setModel(e.target.value); setOffset(0); setSelected(null) }}>
      {rows.map((row) => <option key={row.model} value={row.model}>{modelName(row.model)}</option>)}</Select>
      {list.value && <Select className="output-select" aria-label="Output example" value={current ?? ''} onChange={(e) => setSelected(Number(e.target.value))}>
        {list.value.rows.map((row, index) => <option key={row.index} value={row.index}>{offset + index + 1}. {row.preview}</option>)}</Select>}
    </div>
    {list.value && list.value.total > 30 && <div className="paging"><Button size="small" disabled={offset === 0} onClick={() => { setOffset(offset - 30); setSelected(null) }}><ChevronLeft size={15} aria-hidden />Previous</Button>
      <span>{offset + 1}–{Math.min(offset + 30, list.value.total)} of {list.value.total}</span>
      <Button size="small" disabled={offset + 30 >= list.value.total} onClick={() => { setOffset(offset + 30); setSelected(null) }}>Next<ChevronRight size={15} aria-hidden /></Button></div>}
    {(list.loading || output.loading) && <Loading label="Loading the measured example…" />}
    {(list.error || output.error) && <ErrorState>{list.error || output.error}</ErrorState>}
    {output.value && <div className="output-content">
      <div className="output-pair">{([
        ['Model output', output.value.output], ['Reference', output.value.reference],
      ] as const).map(([label, value]) => <div key={label}><h3>{label}</h3>{Array.isArray(value)
        ? <ul>{value.map((item, index) => <li key={index}>{item}</li>)}</ul> : <p>{value || 'No annotated reference'}</p>}</div>)}</div>
      {output.value.verification_status && <p><Badge tone={output.value.verification_status === 'Verified' ? 'success' : 'neutral'}>{output.value.verification_status}</Badge> {output.value.verification_reason}</p>}
      {output.value.expected_answer && <p><strong>Expected answer:</strong> {output.value.expected_answer}{output.value.qa_answer && ' · Extracted answer: ' + output.value.qa_answer}</p>}
      {output.value.source_ranges?.length ? <p className="muted">Source ranges: {output.value.source_ranges.map((group) => group.join(', ')).join(' · ')}</p> : null}
      <details className="disclosure"><summary>Read source material</summary><p className="source-reading">{output.value.source}</p></details>
      {output.value.attribution && <p className="attribution">{output.value.attribution}</p>}
    </div>}
  </section>
}

function csv(rows: Row[]) {
  const keys = [...new Set(rows.flatMap(Object.keys))]
  const quote = (value: Row[string]) => {
    const text = String(value ?? '')
    return '"' + (/^\s*[=+@-]/.test(text) && typeof value === 'string' ? "'" : '') + text.replaceAll('"', '""') + '"'
  }
  return [keys.map(quote).join(','), ...rows.map((row) => keys.map((key) => quote(row[key])).join(','))].join('\r\n')
}

function HumanRatings({ path, run }: { path: string; run: ResearchRun }) {
  const saved = useLoad<Row[]>(run.files.includes('human_scores.csv') ? path + '/ratings' : null)
  const [metrics, setMetrics] = useState<Row[]>([])
  const [error, setError] = useState('')
  const [working, setWorking] = useState(false)
  const rows = metrics.length ? metrics : saved.value ?? []
  const fields = [...new Set(rows.flatMap(Object.keys))]
  async function score(file: File | undefined) {
    if (!file) return
    setError(''); setWorking(true); setMetrics([])
    try {
      const form = new FormData(); form.set('file', file)
      setMetrics(await api<Row[]>(path + '/ratings', { method: 'POST', body: form }))
    } catch (error) { setError(errorMessage(error)) }
    finally { setWorking(false) }
  }
  return <section className="surface research-panel">
    <div className="section-heading"><div><h2>Human evaluation</h2><p>Reviewers rate summaries and QA-checked questions on a 1–5 scale.</p></div></div>
    {run.rating_form ? <div className="inline-actions">
      <a className="button button-secondary" href={'/api' + path + '/files/human_forms.csv'}><Download size={16} aria-hidden />Blinded rating form</a>
      <label className="button button-secondary file-label"><Upload size={16} aria-hidden />Upload completed ratings<input type="file" aria-label="Upload completed ratings" accept=".csv" disabled={working} onChange={(e) => { void score(e.target.files?.[0]); e.target.value = '' }} /></label>
    </div> : <p className="muted">This run has no blinded form. Eligible runs can use <code>python -m scripts.human_eval &lt;run-folder&gt;</code>.</p>}
    {working && <Loading label="Aggregating reviewer scores…" />}
    {(error || saved.error) && <ErrorState>{error || saved.error}</ErrorState>}
    {rows.length ? <><DataTable rows={rows} fields={fields} label="Aggregated human ratings" />
      {metrics.length ? <Button onClick={() => saveText(csv(rows), 'human_scores.csv', 'text/csv')}><Download size={16} aria-hidden />Download aggregated scores</Button>
        : <a className="button button-secondary" href={'/api' + path + '/files/human_scores.csv'}><Download size={16} aria-hidden />Download saved scores</a>}</> :
      <p className="muted">There are no completed ratings for this run.</p>}
  </section>
}

function Measurements({ path, run, comparison }: { path: string; run: ResearchRun; comparison: boolean }) {
  const [task, setTask] = useState<Task>('summary')
  const [dataset, setDataset] = useState('')
  const [metric, setMetric] = useState('')
  const eligible = run.metrics.filter((row) => row.task === task)
  const datasets = [...new Set(eligible.map((row) => row.dataset))]
  const activeDataset = datasets.includes(dataset) ? dataset : datasets[0]
  const rows = eligible.filter((row) => row.dataset === activeDataset)
  const measured = taskFields[task].filter((field) => rows.some((row) => typeof row[field] === 'number'))
  const activeMetric = measured.includes(metric) ? metric : measured.includes(defaultField[task]) ? defaultField[task] : measured[0]
  return <>
    <section className="surface research-panel">
      {!comparison && <div className="task-tabs" aria-label="Evaluation tasks">{Object.entries(taskNames).map(([key, name]) =>
        <Button key={key} aria-pressed={task === key} onClick={() => { setTask(key as Task); setDataset(''); setMetric('') }}>{name}</Button>)}</div>}
      <div className="section-heading"><div><h2>{taskNames[task]} measurements</h2><p>{readableDate(run.created_at)} · {run.device.toUpperCase()}{run.hardware?.cuda_gpu ? ' · ' + run.hardware.cuda_gpu : ''}</p></div>
        <div className="inline-actions">{['metrics.csv', 'outputs.csv'].filter((key) => run.files.includes(key)).map((key) => <a key={key}
          className="button button-secondary button-small" href={'/api' + path + '/files/' + key}><Download size={14} aria-hidden />{key === 'metrics.csv' ? 'Metrics CSV' : 'Outputs CSV'}</a>)}</div></div>
      {rows.length ? <>
        <div className="filter-bar"><Select aria-label="Benchmark dataset" value={activeDataset} onChange={(e) => setDataset(e.target.value)}>
          {datasets.map((key) => <option key={key} value={key}>{datasetNames[key] ?? key}</option>)}</Select>
          {activeMetric && <Select aria-label="Chart metric" value={activeMetric} onChange={(e) => setMetric(e.target.value)}>
            {measured.map((key) => <option key={key} value={key}>{names[key]}</option>)}</Select>}</div>
        {activeMetric && <EvaluationChart rows={rows} field={activeMetric} />}
        <DataTable rows={rows} fields={['model', 'examples', ...taskFields[task]]} label={taskNames[task] + ' metrics table'} />
        {task === 'question' && !measured.includes('answerability_rate') && <p className="field-help">This run has no research QA measurements. Pending candidates are excluded from verification counts.</p>}
      </> : <EmptyState icon={BarChart3} title={'No ' + taskNames[task].toLowerCase() + ' measurements'} detail="Select another benchmark run or run this evaluation locally." />}
      {run.skipped.length > 0 && <details className="disclosure"><summary>Run diagnostics ({run.skipped.length})</summary><ul>{run.skipped.map((message, index) => <li key={index}>{message}</li>)}</ul></details>}
    </section>
    {!comparison && rows.length > 0 && <Outputs key={task + activeDataset} path={path} rows={rows} dataset={activeDataset} task={task} />}
    <HumanRatings path={path} run={run} />
  </>
}

function Benchmarks({ comparison }: { comparison: boolean }) {
  const runs = useLoad<{ id: string }[]>('/research/runs')
  const [choice, setChoice] = useState('')
  const active = choice || runs.value?.[0]?.id
  const path = active ? '/research/runs/' + encodeURIComponent(active) : null
  const result = useLoad<ResearchRun>(path)
  return <>
    <div className="section-heading"><div><h2>Saved benchmarks</h2><p>Recorded results from local evaluation runs.</p></div>
      {runs.value && runs.value.length > 0 && <Select aria-label="Benchmark run" value={active ?? ''} onChange={(e) => setChoice(e.target.value)}>
        {runs.value.map(({ id }) => <option key={id}>{id}</option>)}</Select>}</div>
    {(runs.loading || result.loading) && <Loading label="Loading benchmark results…" />}
    {(runs.error || result.error) && <ErrorState>{runs.error || result.error} <button className="text-button" onClick={runs.error ? runs.retry : result.retry}>Retry</button></ErrorState>}
    {path && result.value && <Measurements key={path} path={path} run={result.value} comparison={comparison} />}
    {runs.value?.length === 0 && <div className="surface"><EmptyState icon={FlaskConical} title="No benchmarks saved yet"
      detail="Run python -m scripts.benchmark to populate the Research Lab." /></div>}
  </>
}

function DocumentComparison() {
  const { documents, active, revision } = useFlow()
  const [selection, setSelection] = useState('')
  const [excluded, setExcluded] = useState<string[]>([])
  const id = selection || (documents.some((document) => document.id === active) ? active : documents[0]?.id)
  const data = useLoad<StudyDocument>(id ? '/documents/' + id : null, revision)
  const rows = Object.values(data.value?.summaries ?? {})
  return <section className="surface research-panel">
    <div className="section-heading"><div><h2>Compare on a document</h2><p>Read saved summaries side by side for the same source.</p></div>
      {documents.length > 0 && <Select aria-label="Document to compare" value={id ?? ''} onChange={(e) => { setSelection(e.target.value); setExcluded([]) }}>
        {documents.map((document) => <option key={document.id} value={document.id}>{document.name}</option>)}</Select>}</div>
    {data.loading ? <Loading label="Loading saved summaries…" /> : data.error ? <ErrorState>{data.error}</ErrorState> : rows.length ? <>
      <div className="inline-actions compare-filters">{rows.map((row) => <label key={row.model} className="check-field"><input type="checkbox" checked={!excluded.includes(row.model)} onChange={() =>
        setExcluded(excluded.includes(row.model) ? excluded.filter((key) => key !== row.model) : [...excluded, row.model])} />{summaries[row.model]}</label>)}</div>
      {rows.every((row) => excluded.includes(row.model)) ? <p className="muted">Select a summary to display.</p>
        : <div className="comparison-grid">{rows.filter((row) => !excluded.includes(row.model)).map((row) => <SummaryViewer compact result={row} name={data.value?.name ?? ''} key={row.model} />)}</div>}</>
      : <EmptyState icon={BookOpen} title="No saved summaries to compare" detail="Generate summaries for the same document with different models."
        action={<Link className="button button-secondary" to={id ? '/study/' + id : '/tools/summary'}>Open Summarizer</Link>} />}
  </section>
}

export function ResearchPage({ comparison = false }: { comparison?: boolean }) {
  const { config, configError } = useFlow()
  return <div className="page research-page">
    <PageHeading title={comparison ? 'Model Comparison' : 'Evaluation Results'}
      description={comparison ? 'Compare summarizers on the same material and inspect their measured performance.'
        : 'Explore measured performance for summaries, concepts, and study questions.'}
      action={comparison && <Link className="button button-secondary" to="/settings#models"><ShieldCheck size={16} aria-hidden />Model setup</Link>} />
    {comparison && <><section className="surface research-panel"><div className="section-heading"><div><h2>Summarizer availability</h2><p>Local algorithms and checkpoints used by the study workspace.</p></div></div>
      {configError ? <ErrorState>{configError}</ErrorState> : config ? <div className="availability-grid">{config.models.filter((model) => model.purpose === 'Summarization').map((model) =>
        <div className="availability-tile" key={model.key}><span><FileChartColumn size={18} aria-hidden /></span><strong>{modelName(model.name)}</strong><Badge tone={model.ready ? 'success' : 'warning'}>{model.status}</Badge><small>{model.checkpoint ?? model.kind}</small></div>)}</div> : <Loading />}
    </section><DocumentComparison /></>}
    <Benchmarks comparison={comparison} />
  </div>
}
