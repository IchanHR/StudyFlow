import { BookOpen, BrainCircuit, Check, Cpu, FlaskConical, Info, Moon, RefreshCw, ShieldCheck, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'
import { Link, useLocation } from 'react-router-dom'
import { formatBytes, formattedNumber } from './client'
import { useFlow } from './state'
import { Badge, Button, EmptyState, ErrorState, Loading, PageHeading, SearchField, Select } from './ui'

const academicTitle = 'Automated Summarization and Study-Question Generation from Academic Material'

export function Settings() {
  const { theme, toggleTheme, config, configError, refreshModels, job } = useFlow()
  const [query, setQuery] = useState('')
  const [purpose, setPurpose] = useState('')
  const { hash } = useLocation()
  useEffect(() => {
    if (hash === '#models') document.getElementById('models')?.scrollIntoView()
  }, [hash])
  const models = config?.models.filter((model) =>
    (!purpose || model.purpose === purpose) && (model.name + ' ' + model.purpose).toLowerCase().includes(query.trim().toLowerCase()))
  const purposes = [...new Set(config?.models.map((item) => item.purpose))]
  return <div className="page settings-page">
    <PageHeading title="Settings" description="Manage appearance and check the study server’s model setup." />
    <section className="surface settings-panel"><div className="section-heading"><div><h2>Appearance</h2><p>Your theme is remembered in this browser.</p></div></div>
      <div className="theme-options">{(['light', 'dark'] as const).map((option) => <Button key={option} aria-pressed={theme === option}
        onClick={() => { if (theme !== option) toggleTheme() }}>{option === 'light' ? <Sun size={17} aria-hidden /> : <Moon size={17} aria-hidden />}
        {option === 'light' ? 'Light' : 'Dark'}{theme === option && <Check size={15} aria-hidden />}</Button>)}</div>
    </section>
    <section id="models"><div className="section-heading"><div><h2>Model management</h2><p>Check which models and checkpoints are available on the study server.</p></div>
      <Button onClick={refreshModels}><RefreshCw size={16} aria-hidden />Refresh status</Button></div>
      {configError ? <ErrorState>{configError}</ErrorState> : !config ? <Loading label="Checking local checkpoints…" /> : <>
        <div className="surface settings-panel model-config"><div><span className="quick-icon violet"><Cpu size={20} aria-hidden /></span><div><h3>Processing device</h3>
          <p>{config.device_error || 'Neural inference uses ' + config.device.toUpperCase() + '.'}</p></div></div>
          <Badge tone={config.device_error ? 'error' : 'success'}>{config.device.toUpperCase()}</Badge>
        </div>
        <div className="filter-bar"><SearchField value={query} onChange={setQuery} placeholder="Search models" /><Select aria-label="Filter models by purpose" value={purpose}
          onChange={(event) => setPurpose(event.target.value)}><option value="">All purposes</option>{purposes.map((text) => <option key={text}>{text}</option>)}</Select></div>
        {models?.length ? <div className="model-grid">{models.map((model) => {
          const loading = job?.model_key === model.key && /^Loading/.test(job.stage)
          return <article className="surface model-card" key={model.key}><div className="model-card-heading"><span className="quick-icon violet"><BrainCircuit size={19} aria-hidden /></span>
            <Badge tone={loading ? 'accent' : model.ready ? 'success' : model.status === 'Error' ? 'error' : 'warning'}>{loading ? 'Loading' : model.status}</Badge></div>
            <h3>{model.name}</h3><p>{model.purpose}</p><dl>
              <div><dt>Type</dt><dd>{model.kind}</dd></div><div><dt>Device</dt><dd>{model.device.toUpperCase()}</dd></div>
              {model.checkpoint && <div><dt>Checkpoint</dt><dd>{model.checkpoint}</dd></div>}
              {model.weight_bytes !== null && <div><dt>Weights</dt><dd>{formatBytes(model.weight_bytes)}</dd></div>}
              {model.trained_steps !== null && <div><dt>Training steps</dt><dd>{formattedNumber(model.trained_steps)}</dd></div>}
            </dl><p className="model-card-detail">{loading ? job?.stage : model.detail}</p>
          </article>
        })}</div> : <div className="surface"><EmptyState title="No matching models" detail="Try another search or purpose." /></div>}
      </>}
    </section>
    <section className="surface settings-panel"><div className="section-heading"><div><h2>Configure local models</h2>
      <p>Run these commands with the same Python environment as the application.</p></div></div>
      <div className="prose-block"><pre>python -m scripts.download_models qa keybert zero bertscore</pre>
        <p>Set <code>STUDY_DEVICE</code>, <code>STUDY_MODEL_DIR</code>, or <code>STUDYFLOW_NAME</code> in <code>.env</code> and restart StudyFlow to change the device, checkpoint location, or product name.</p>
        <p>Fine-tuned models need an exported checkpoint and its training manifest. See the project README for the four training commands and dataset setup.</p></div>
    </section>
  </div>
}

export function Methodology() {
  return <div className="page reading-page">
    <PageHeading title="Methodology" description={academicTitle} />
    <div className="surface article-page">
      <section><BookOpen size={22} aria-hidden /><div><h2>Document summarization</h2>
        <p>Lead-k selects the first k sentences of each source unit. TextRank ranks sentences with PageRank over a sparse TF-IDF cosine graph, then restores source order.
          BART-base and T5-base learn from arXiv articles and abstracts. A local instruction model provides a zero-shot comparison.</p>
        <p>Neural generation packs sentences into tokenizer-budgeted chunks. Optional second-pass generation condenses the combined draft when it fits.
          Source ranges identify the supplied inputs. Engaging with the original material remains important when checking generated claims.</p></div></section>
      <section><BrainCircuit size={22} aria-hidden /><div><h2>Concept extraction and questions</h2>
        <p>spaCy detects named entities and noun phrases. The pipeline ranks noun phrases by TF-IDF and supports an independent lexical keyphrase method.
          KeyBERT uses local sentence embeddings. Scores belong to their own methods.</p>
        <p>Rule-based cloze masks a source span. T5 receives the target answer explicitly marked in context and generates a question. An independent extractive QA model
          predicts a span from the original passage. Normalized exact match, token F1, and an optional confidence threshold control which questions become available for study.</p></div></section>
      <section><FlaskConical size={22} aria-hidden /><div><h2>Held-out benchmarks</h2>
        <p>Summary evaluation uses the prepared arXiv test split and OpenStax textbook sections. OpenStax publisher summaries and glossaries supply references.
          SQuAD follows the published Du article split. The research QA head uses different supervised data from the held-out articles.
          Both question-generation methods receive the same annotated answer span.</p>
        <p>Summaries report ROUGE and BERTScore. Concept extraction reports precision, recall, and F1. Questions report BLEU-4, ROUGE-L, BERTScore, and answer verification when run.
          Timing is measured after warmup and model-loading time is recorded separately. CPU process memory and CUDA peak allocated memory have different meanings.</p></div></section>
      <section><ShieldCheck size={22} aria-hidden /><div><h2>Human review and research targets</h2>
        <p>Blinded reviewers score summary faithfulness, coverage, and readability and question fluency, answerability, and usefulness. The workflow averages ratings per item before comparing groups.</p>
        <p>Research targets include beating both extractive baselines on ROUGE-L and BERTScore across both summary corpora, achieving mean human faithfulness of at least 4.0,
          improving automatic T5 question metrics over cloze, and reaching a usefulness score of 4 or more for at least 70% of verified cards. View measured results to see which comparisons are available.</p>
        <Link className="button button-secondary" to="/research/evaluation">Open evaluation results</Link></div></section>
    </div>
  </div>
}

export function About() {
  const { config } = useFlow()
  const name = config?.name ?? 'StudyFlow'
  return <div className="page reading-page"><PageHeading title="About project" description="The academic project behind your study workspace." />
    <article className="surface article-page about-page"><div className="about-brand"><img src="/studyflow.svg" alt="" /><div><h2>{name}</h2><p>Understand more. Study smarter.</p></div></div>
      <section><Info size={22} aria-hidden /><div><h2>{academicTitle}</h2>
        <p>The project studies how NLP can help students turn academic material into usable summaries, concepts, and questions grounded in their source documents.</p>
        {config && <p>{config.hosted
          ? 'Document extraction and inference run on the study server. People with access to this deployment share its library and generated study materials.'
          : 'Document extraction and inference run locally. The library keeps extracted text and generated study materials on this computer.'} Optional checkpoint downloads and public dataset preparation run separately.</p>}</div></section>
      <section><BookOpen size={22} aria-hidden /><div><h2>Study with the source in view</h2>
        <p>Choose a summary model, inspect its source references, and review questions that passed the independent extractive QA check. Source references help you audit what you study.</p>
        <div className="inline-actions"><Link className="button button-primary" to="/new">Start a study session</Link><Link className="button button-secondary" to="/research/methodology">Read methodology</Link></div></div></section>
    </article></div>
}
