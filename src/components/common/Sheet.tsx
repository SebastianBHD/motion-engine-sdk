"use client";
/**
 * Non-modal sheet (right side or bottom). The live view stays visible and interactive while it is open, and the
 * content is unmounted when closed — so a closed sheet costs nothing and opening/closing never touches a runtime.
 * Escape closes the most recently opened sheet.
 */
import { useEffect, useRef, type ReactNode } from "react";

const stack: (() => void)[] = [];

export function Sheet({ open, onClose, title, side, className = "", actions, children }: {
  open: boolean; onClose: () => void; title: string; side: "right" | "bottom"; className?: string; actions?: ReactNode; children: ReactNode;
}) {
  const ref = useRef<HTMLElement | null>(null);
  const closeRef = useRef(onClose);
  useEffect(() => { closeRef.current = onClose; });
  useEffect(() => {
    if (!open) return;
    const close = () => closeRef.current();
    stack.push(close);
    const onKey = (e: KeyboardEvent) => { if (e.key === "Escape" && stack[stack.length - 1] === close) close(); };
    window.addEventListener("keydown", onKey);
    ref.current?.focus();
    return () => { window.removeEventListener("keydown", onKey); stack.splice(stack.indexOf(close), 1); };
  }, [open]);
  if (!open) return null;
  return <aside ref={ref} tabIndex={-1} role="dialog" aria-modal="false" aria-label={title} className={`sheet sheet-${side} ${className}`}>
    <header className="sheet-header">
      <h2>{title}</h2>
      <div className="sheet-actions">{actions}<button type="button" className="icon-button" aria-label={`Close ${title}`} onClick={onClose}>✕</button></div>
    </header>
    <div className="sheet-body">{children}</div>
  </aside>;
}
