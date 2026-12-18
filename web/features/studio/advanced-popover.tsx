"use client";

import { useEffect, useRef } from "react";
import { epsFromIso } from "../../domain/policy";
import type { StudioModel } from "../../application/selectors";
import { IconButton, XIcon } from "./ui";

function Switch({
  on,
  label,
  disabled,
  title,
  onClick,
}: {
  on: boolean;
  label: string;
  disabled?: boolean;
  title?: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={on}
      aria-label={label}
      title={title ?? label}
      disabled={disabled}
      onClick={onClick}
      className={`relative inline-flex h-4 w-7 shrink-0 items-center rounded-full transition-colors focus-visible:ring-2 focus-visible:ring-accent focus-visible:ring-offset-2 focus-visible:ring-offset-surface disabled:cursor-not-allowed disabled:opacity-40 ${
        on ? "bg-ink" : "bg-line-strong"
      }`}
    >
      <span
        className={`absolute h-3 w-3 rounded-full bg-white transition-transform ${
          on ? "translate-x-3.5" : "translate-x-0.5"
        }`}
      />
    </button>
  );
}

export function AdvancedPopover({
  model,
  open,
  onClose,
  onNoise,
  onSoftness,
}: {
  model: StudioModel;
  open: boolean;
  onClose: () => void;
  onNoise: (on: boolean) => void;
  onSoftness: (value: number) => void;
}) {
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        onClose();
      }
    };
    document.addEventListener("keydown", onKey);
    return () => document.removeEventListener("keydown", onKey);
  }, [open, onClose]);

  const panelRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (open) panelRef.current?.querySelector<HTMLButtonElement>("button")?.focus();
  }, [open]);

  if (!open) return null;

  return (
    <div className="fixed inset-0 z-30" onClick={onClose}>
      <div className="absolute inset-0" aria-hidden="true" />
      <div
        ref={panelRef}
        id="advanced-popover"
        role="dialog"
        aria-label="Advanced"
        onClick={(e) => e.stopPropagation()}
        className="absolute right-4 bottom-20 w-80 max-w-[calc(100vw-2rem)] rounded-lg border border-line bg-surface p-3 shadow-[0_8px_24px_rgba(0,0,0,0.12)]"
      >
        <div className="mb-2 flex items-center justify-between">
          <p className="text-[13px] font-semibold tracking-tight text-ink">Advanced</p>
          <IconButton label="Close advanced" onClick={onClose}>
            <XIcon />
          </IconButton>
        </div>

        {model.noiseIso !== null && (
          <div className="border-t border-line py-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-[13px] font-medium text-ink">Noise tolerance</p>
                <p className="num mt-0.5 text-[11px] text-muted">
                  ISO {model.noiseIso} · ε {epsFromIso(model.noiseIso).toFixed(2)}
                </p>
              </div>
              <Switch
                on={model.noiseOn}
                label={`Noise · ISO ${model.noiseIso}`}
                title="Arm the noise-tolerant path; exact block sums are waived"
                onClick={() => onNoise(!model.noiseOn)}
              />
            </div>
            <p className="mt-2 text-[11px] leading-4 text-faint">Waives exact block sums.</p>
          </div>
        )}

        {model.canSoftness && (
          <div className="border-t border-line py-3">
            <div className="flex items-start justify-between gap-3">
              <div>
                <p className="text-[13px] font-medium text-ink">Lens softness</p>
                <p className="num mt-0.5 text-[11px] text-muted">σ 0.45 LR px · opt-in</p>
              </div>
              <Switch
                on={model.softness > 0}
                label={`Softness · σ ${model.softness > 0 ? model.softness.toFixed(2) : "off"}`}
                disabled={model.noiseOn}
                title={
                  model.noiseOn
                    ? "Softness cannot be combined with noise tolerance"
                    : "Reconstruct against a declared lens blur; block sums are waived"
                }
                onClick={() => onSoftness(model.softness > 0 ? 0 : 0.45)}
              />
            </div>
            <p className="mt-2 text-[11px] leading-4 text-faint">
              Costs a few times the default loop; waives exact block sums.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
