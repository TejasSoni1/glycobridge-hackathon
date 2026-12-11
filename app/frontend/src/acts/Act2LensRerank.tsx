import type { Analysis, ApiMode, RerankLens } from '../types';
import { DriverLens } from '../components/DriversAndCounterfactualCard';
import { actWhisper } from '../data/actCopy';

// ---------------------------------------------------------------------------
// Act 2 · Clinical Lens Reranking (DESIGN_SPEC_V2 §5.2) — Cohere Rerank as a
// clinical instrument; the judge watches thinking happen live. No giant
// numeral (statutory exception): the focal object is the ranked driver list
// itself, full-width at a 640–760px measure. Two dominant elements — the
// segmented control and the gliding rows. Zero PHI.
// ---------------------------------------------------------------------------

export interface Act2Props {
  analysis: Analysis;
  apiMode: ApiMode;
  lens: RerankLens;
  onLensChange: (lens: RerankLens, query?: string) => void;
}

export default function Act2LensRerank({ analysis, apiMode, lens, onLensChange }: Act2Props) {
  return (
    <article aria-label="Act 2 — Clinical lenses" className="glyco-act-in mx-auto w-full max-w-[760px]">
      <div className="flex items-baseline justify-between gap-4">
        <span className="kicker">02 · CLINICAL LENSES</span>
        <span className="whisper">{actWhisper(1, apiMode)}</span>
      </div>
      <h1 className="mt-3 font-display text-[28px] font-medium leading-tight text-ink">
        Ask the model what matters right now.
      </h1>
      <p className="mt-2 text-[14px] text-ink-60">Same patient. Different question. Different order.</p>

      <div className="mt-8">
        <DriverLens analysis={analysis} lens={lens} onLensChange={onLensChange} />
      </div>
    </article>
  );
}
