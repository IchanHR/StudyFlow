import {
  BookOpen, BrainCircuit, ChartNoAxesCombined, ChevronRight, ClipboardCheck, Files, FlaskConical,
  House, Info, Layers3, ListTree, Menu, Moon, PanelLeftClose, PanelLeftOpen, Plus, Search, Settings2,
  Sun, X, type LucideIcon,
} from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import { Link, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { useFlow, useLocal } from './state'
import { Button, cn, FileIcon, IconButton, SearchField, Toast } from './ui'
import { tabNames, type Tab } from './types'

const groups: { label?: string; links: { label: string; path: string; icon: LucideIcon }[] }[] = [
  { links: [{ label: 'Home', path: '/', icon: House }, { label: 'My Library', path: '/library', icon: Files },
    { label: 'New Study Session', path: '/new', icon: Plus }] },
  { label: 'Study tools', links: [{ label: 'Summarizer', path: '/tools/summary', icon: BookOpen },
    { label: 'Flashcards', path: '/tools/flashcards', icon: Layers3 }, { label: 'Practice Quiz', path: '/tools/quiz', icon: ClipboardCheck },
    { label: 'Key Concepts', path: '/tools/concepts', icon: BrainCircuit }] },
  { label: 'Research lab', links: [{ label: 'Model Comparison', path: '/research/comparison', icon: ChartNoAxesCombined },
    { label: 'Evaluation Results', path: '/research/evaluation', icon: FlaskConical }, { label: 'Methodology', path: '/research/methodology', icon: ListTree }] },
]
const settings = { label: 'Settings', path: '/settings', icon: Settings2 }
const about = { label: 'About project', path: '/about', icon: Info }
const pages = [...groups.flatMap((group) => group.links), settings, about]

function GlobalSearch({ close }: { close: () => void }) {
  const { documents } = useFlow()
  const [query, setQuery] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  const navigate = useNavigate()
  useEffect(() => {
    const node = dialog.current
    node?.showModal()
    node?.querySelector('input')?.focus()
    return () => node?.close()
  }, [])
  const term = query.trim().toLowerCase()
  const matches = documents.filter((document) => document.name.toLowerCase().includes(term)).slice(0, 8)
  const links = pages.filter((page) => page.label.toLowerCase().includes(term)).slice(0, term ? 8 : 4)
  const go = (path: string) => { navigate(path); close() }
  return <dialog ref={dialog} className="search-dialog" aria-labelledby="global-search-title"
    onCancel={close} onClick={(event) => { if (event.currentTarget === event.target) close() }}>
    <form className="search-dialog-inner" onSubmit={(event) => {
      event.preventDefault()
      if (matches[0]) go('/study/' + matches[0].id)
      else if (links[0]) go(links[0].path)
    }}>
      <div className="search-dialog-head"><h2 id="global-search-title">Search workspace</h2><IconButton label="Close search" icon={X} onClick={close} /></div>
      <SearchField value={query} onChange={setQuery} placeholder="Search documents or pages" />
      {matches.length > 0 && <div className="search-results"><small>Documents</small>{matches.map((document) =>
        <button type="button" key={document.id} onClick={() => go('/study/' + document.id)}><FileIcon type={document.file_type} /><span>{document.name}</span></button>)}</div>}
      {links.length > 0 && <div className="search-results"><small>Pages</small>{links.map(({ path, label, icon: Icon }) =>
        <button type="button" key={path} onClick={() => go(path)}><Icon size={17} aria-hidden /><span>{label}</span></button>)}</div>}
      {matches.length + links.length === 0 && <p className="muted">No documents or pages match your search.</p>}
    </form>
  </dialog>
}

export function AppShell() {
  const { config, configError, active, documents, theme, toggleTheme, job, busy, notice, clearNotice } = useFlow()
  const [collapsed, setCollapsed] = useLocal<'yes' | 'no'>('sidebar',
    window.innerWidth >= 768 && window.innerWidth < 1120 ? 'yes' : 'no')
  const [drawer, setDrawer] = useState(false)
  const drawerWasOpen = useRef(false)
  const [search, setSearch] = useState(false)
  const location = useLocation()
  const [, route, id, tab] = location.pathname.split('/')
  const selectedTab = route === 'study' ? (tab || 'summary') as Tab : null
  const activePath = selectedTab ? '/tools/' + selectedTab : location.pathname
  const currentDoc = documents.find((item) => item.id === id)
  const title = selectedTab ? tabNames[selectedTab] ?? 'Study workspace' : pages.find((item) => item.path === activePath)?.label ?? 'StudyFlow'
  const name = config?.name ?? 'StudyFlow'
  const themeLabel = theme === 'light' ? 'Dark mode' : 'Light mode'
  const ThemeIcon = theme === 'light' ? Moon : Sun

  useEffect(() => { setDrawer(false) }, [location.pathname])
  useEffect(() => {
    const mobile = window.matchMedia('(max-width: 767px)')
    function closeOnDesktop() { if (!mobile.matches) setDrawer(false) }
    mobile.addEventListener('change', closeOnDesktop)
    return () => mobile.removeEventListener('change', closeOnDesktop)
  }, [])
  useEffect(() => {
    if (drawer) document.querySelector<HTMLButtonElement>('.mobile-close')?.focus()
    else if (drawerWasOpen.current) document.querySelector<HTMLButtonElement>('.mobile-menu')?.focus()
    drawerWasOpen.current = drawer
  }, [drawer])
  useEffect(() => {
    function keys(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        setSearch((previous) => !previous)
      }
      if (event.key === 'Escape') setDrawer(false)
    }
    window.addEventListener('keydown', keys)
    return () => window.removeEventListener('keydown', keys)
  }, [])

  function navLink({ label, path, icon: Icon }: typeof settings) {
    const activeLink = activePath === path
    return <Link key={path} className={cn('nav-link', activeLink && 'nav-active', path === '/new' && 'nav-new')}
      to={path.startsWith('/tools/') && documents.some((item) => item.id === active) ? '/study/' + active + '/' + path.split('/').at(-1) : path}
      title={label} aria-current={activeLink ? 'page' : undefined} onClick={() => setDrawer(false)}>
      <Icon size={18} strokeWidth={1.8} aria-hidden /><span>{label}</span></Link>
  }

  return <div className={cn('app-shell', collapsed === 'yes' && 'shell-collapsed', drawer && 'drawer-open')}>
    <a className="skip-link" href="#main-content">Skip to main content</a>
    {drawer && <button type="button" className="drawer-backdrop" onClick={() => setDrawer(false)} aria-label="Close navigation" />}
    <aside className="app-sidebar" id="application-navigation">
      <div className="brand-row"><Link className="brand" to="/" aria-label={name + ' home'}><img src="/studyflow.svg" alt="" /><span>{name}</span></Link>
        <IconButton className="desktop-close" icon={collapsed === 'yes' ? PanelLeftOpen : PanelLeftClose} label={collapsed === 'yes' ? 'Expand sidebar' : 'Collapse sidebar'} onClick={() => setCollapsed(collapsed === 'yes' ? 'no' : 'yes')} />
        <IconButton className="mobile-close" icon={X} label="Close navigation" onClick={() => setDrawer(false)} /></div>
      <nav className="sidebar-navigation" aria-label="Application">
        {groups.map((group) => <div className="nav-group" key={group.label ?? 'workspace'}>
          {group.label && <p className="nav-section-label">{group.label}</p>}{group.links.map(navLink)}
        </div>)}
      </nav>
      <div className="nav-footer">
        {navLink(settings)}
        <button className="nav-link" type="button" onClick={toggleTheme} title={themeLabel}><ThemeIcon size={18} strokeWidth={1.8} aria-hidden /><span>{themeLabel}</span></button>
        {navLink(about)}
      </div>
    </aside>
    <div className="app-body" inert={drawer}>
      <header className="app-header">
        <div className="breadcrumbs"><IconButton className="mobile-menu" label="Open navigation" icon={Menu} aria-controls="application-navigation" aria-expanded={drawer} onClick={() => setDrawer(true)} />
          {selectedTab ? <><Link to="/library">My Library</Link><ChevronRight size={14} aria-hidden />
            {currentDoc && <><Link className="breadcrumb-file" to={'/study/' + currentDoc.id}>{currentDoc.name}</Link><ChevronRight className="breadcrumb-file" size={14} aria-hidden /></>}</> : <span className="breadcrumb-root">Workspace</span>}
          {!selectedTab && <ChevronRight size={14} className="breadcrumb-root" aria-hidden />}<strong>{title}</strong>
        </div>
        <div className="header-actions">
          <Button className="global-search-trigger" onClick={() => setSearch(true)} aria-label="Search workspace"><Search size={16} aria-hidden /><span>Search</span><kbd>Ctrl K</kbd></Button>
          <span className={cn('status-chip', (busy || configError || config?.device === 'unavailable') && 'status-attention')} title={job?.stage ?? configError ?? config?.device_error ?? 'Study server connected'}><i />{busy ? 'Processing' : configError ? 'Offline' : config?.device === 'unavailable' ? 'Device issue' : config ? config.hosted ? 'Hosted mode' : 'Local mode' : 'Connecting'}</span>
          <IconButton className="header-theme" icon={ThemeIcon} label={themeLabel} onClick={toggleTheme} />
        </div>
      </header>
      <main className="app-content" id="main-content" tabIndex={-1}><Outlet /></main>
    </div>
    {search && <GlobalSearch close={() => setSearch(false)} />}
    {notice && <Toast {...notice} close={clearNotice} />}
  </div>
}
