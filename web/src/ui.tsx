import * as AlertDialog from '@radix-ui/react-alert-dialog'
import { cva, type VariantProps } from 'class-variance-authority'
import { clsx, type ClassValue } from 'clsx'
import { AlertCircle, Check, ChevronDown, FileText, FolderOpen, LoaderCircle, Search, X, type LucideIcon } from 'lucide-react'
import type { ButtonHTMLAttributes, ComponentPropsWithRef, ReactNode, SelectHTMLAttributes } from 'react'
import { twMerge } from 'tailwind-merge'
import type { FileType, Job } from './types'

export const cn = (...values: ClassValue[]) => twMerge(clsx(values))

const buttonVariants = cva('button', {
  variants: { variant: { primary: 'button-primary', secondary: 'button-secondary', ghost: 'button-ghost', danger: 'button-danger' },
    size: { normal: '', small: 'button-small', icon: 'button-icon' } },
  defaultVariants: { variant: 'secondary', size: 'normal' },
})

export function Button({ className, variant, size, type = 'button', ...props }:
  ComponentPropsWithRef<'button'> & VariantProps<typeof buttonVariants>) {
  return <button className={cn(buttonVariants({ variant, size }), className)} type={type} {...props} />
}

export function IconButton({ label, icon: Icon, ...props }: ButtonHTMLAttributes<HTMLButtonElement> & { label: string; icon: LucideIcon }) {
  return <Button variant="ghost" size="icon" aria-label={label} title={label} {...props}><Icon size={18} aria-hidden /></Button>
}

export function FileIcon({ type }: { type: FileType }) {
  return <span className={cn('file-icon', type.toLowerCase())}><FileText size={19} strokeWidth={1.8} aria-hidden /></span>
}

export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: 'neutral' | 'accent' | 'success' | 'warning' | 'error' }) {
  return <span className={cn('badge', 'badge-' + tone)}>{children}</span>
}

export function Select({ children, className, ...props }: SelectHTMLAttributes<HTMLSelectElement>) {
  return <span className={cn('select-wrap', className)}><select {...props}>{children}</select><ChevronDown size={15} aria-hidden /></span>
}

export function SearchField({ value, onChange, placeholder }: { value: string; onChange: (value: string) => void; placeholder: string }) {
  return <label className="search-field"><Search size={17} aria-hidden /><input type="search" aria-label={placeholder} value={value} onChange={(e) => onChange(e.target.value)} placeholder={placeholder} /></label>
}

export function PageHeading({ title, description, action }: { title: string; description?: string; action?: ReactNode }) {
  return <div className="page-heading"><div><h1>{title}</h1>{description && <p>{description}</p>}</div>{action}</div>
}

export function EmptyState({ title, detail, icon: Icon = FolderOpen, action }: { title: string; detail?: string; icon?: LucideIcon; action?: ReactNode }) {
  return <div className="empty-state"><span className="empty-icon"><Icon size={22} aria-hidden /></span><h3>{title}</h3>{detail && <p>{detail}</p>}{action}</div>
}

export function ErrorState({ children }: { children: ReactNode }) {
  return <div className="notice notice-error" role="alert"><AlertCircle size={18} aria-hidden /><div>{children}</div></div>
}

export function Loading({ label = 'Loading…' }: { label?: string }) {
  return <div className="loading-state" role="status"><LoaderCircle className="spin" size={18} aria-hidden />{label}<span className="skeleton" aria-hidden /></div>
}

export function Progress({ value, label }: { value: number; label: string }) {
  return <progress aria-label={label} value={Math.max(0, Math.min(1, value))} max={1} className="progress-track" />
}

export function ProcessingIndicator({ job }: { job: Job }) {
  return <div className="processing" role="status"><div><LoaderCircle className="spin" size={18} aria-hidden /><strong>{job.stage}</strong><small>{job.elapsed.toFixed(1)} s</small></div>
    {job.progress === null ? <div className="processing-unknown" aria-hidden /> : <Progress value={job.progress} label={job.stage} />}</div>
}

export function ConfirmDialog({ open, onOpenChange, title, description, confirm, children, danger = false, busy = false, onConfirm }:
  { open: boolean; onOpenChange: (open: boolean) => void; title: string; description: string; confirm: string; children?: ReactNode;
    danger?: boolean; busy?: boolean; onConfirm: () => void }) {
  return <AlertDialog.Root open={open} onOpenChange={onOpenChange}><AlertDialog.Portal>
    <AlertDialog.Overlay className="dialog-backdrop" />
    <AlertDialog.Content className="dialog">
      <AlertDialog.Title>{title}</AlertDialog.Title><AlertDialog.Description>{description}</AlertDialog.Description>
      {children}
      <div className="dialog-actions"><AlertDialog.Cancel asChild><Button disabled={busy}>Cancel</Button></AlertDialog.Cancel>
        <Button variant={danger ? 'danger' : 'primary'} disabled={busy} onClick={onConfirm}>{confirm}</Button></div>
    </AlertDialog.Content>
  </AlertDialog.Portal></AlertDialog.Root>
}

export function Toast({ message, error, close }: { message: string; error: boolean; close: () => void }) {
  const Icon = error ? AlertCircle : Check
  return <div className={cn('toast', error && 'toast-error')} role={error ? 'alert' : 'status'}><Icon size={18} aria-hidden /><span>{message}</span><IconButton icon={X} label="Dismiss notification" onClick={close} /></div>
}
