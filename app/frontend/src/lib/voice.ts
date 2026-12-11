import type { RerankEntry, RerankLens, RerankResult, ShapDriver, VoiceAction, VoiceCommandResult } from '../types';

// ---------------------------------------------------------------------------
// Hands-free physician voice control — client-side intent routing.
// POST /api/voice-command (command-a-plus-05-2026) is tried first; when the
// backend is unreachable this module parses the transcript locally so the
// Demo Snapshot stays 100% interactive. All cases SYNTHETIC · ZERO PHI.
// ---------------------------------------------------------------------------

/** The 4 crisp stage-demo bedside presets (VoiceCommandBar 1-click chips).
 *  preset_id must match the backend's VoiceCommandBody literal exactly
 *  ('titrate_gupta', 'rerank_renal', 'hindi_discharge', 'ask_linagliptin') —
 *  it rides along to POST /api/voice-command so a reachable live Cohere
 *  backend routes the chip server-side (Live badge, not local fallback). */
export const VOICE_PRESETS: { label: string; preset_id: string; command: string }[] = [
  { label: 'Titration order', preset_id: 'titrate_gupta', command: 'Hold metformin & empagliflozin, cut glargine to 10U, q4h POCT' },
  { label: 'Rerank renal', preset_id: 'rerank_renal', command: 'Rerank risk drivers by renal clearance' },
  { label: 'Hindi card', preset_id: 'hindi_discharge', command: 'Show Hindi patient discharge card' },
  { label: 'Ask: linagliptin', preset_id: 'ask_linagliptin', command: 'Can she safely stay on linagliptin?' },
];

const HOLD_VERB = /\b(hold|stop|pause|discontinue|dc)\b/i;
const RESUME_VERB = /\b(resume|restart|continue)\b/i;
const GLARGINE_DOSE = /glargine[^.?!]*?(\d+(?:\.\d+)?)\s*(?:u\b|units?\b)/i;

/** Parse a physician transcript into workstation actions (local intent route). */
export function parseVoiceCommandLocal(transcript: string): VoiceAction[] {
  const text = transcript.trim();
  const actions: VoiceAction[] = [];
  // Segment on comma/semicolon so multi-order commands map 1:1. Periods stay
  // in-clause to preserve decimal doses ("glargine 10.5 U").
  const segments = text.split(/[,;]/).map((s) => s.trim()).filter(Boolean);
  const clauses = segments.length > 0 ? segments : [text];

  const medToggles: { pattern: RegExp; lever: 'hold_metformin' | 'hold_empagliflozin' | 'hold_sulfonylurea' }[] = [
    { pattern: /metformin|glucophage/i, lever: 'hold_metformin' },
    { pattern: /empagliflozin|sglt2|jardiance/i, lever: 'hold_empagliflozin' },
    { pattern: /sulfonylurea|glimepiride|glyburide|gliclazide|glipizide/i, lever: 'hold_sulfonylurea' },
  ];

  for (const clause of clauses) {
    for (const { pattern, lever } of medToggles) {
      if (!pattern.test(clause)) continue;
      if (RESUME_VERB.test(clause)) actions.push({ type: 'toggle_lever', lever, value: false });
      else if (HOLD_VERB.test(clause)) actions.push({ type: 'toggle_lever', lever, value: true });
    }
    if (/q4h|every\s*4\s*(?:h|hr|hrs|hours?)|poct|point[- ]of[- ]care/i.test(clause)) {
      // "Stop/hold q4h POCT" turns monitoring off; start/resume/plain order = on.
      actions.push({ type: 'toggle_lever', lever: 'q4h_poct_monitoring', value: !HOLD_VERB.test(clause) });
    }
    const dose = GLARGINE_DOSE.exec(clause);
    if (dose && /(cut|reduce|lower|decrease|set|glargine)/i.test(clause)) {
      const units = Math.max(0, Math.round(parseFloat(dose[1])));
      actions.push({ type: 'set_glargine', units });
    }
  }

  // Rerank lens routing — "Rerank risk drivers by renal clearance" etc.
  if (/\b(rerank|re-rank|rank|sort)\b/i.test(text)) {
    let lens: Exclude<RerankLens, 'ml'> = 'modifiable';
    if (/renal|kidney|clearance|creatinine|egfr|aki/i.test(text)) lens = 'renal';
    else if (/overnight|night|nocturnal/i.test(text)) lens = 'overnight';
    actions.push({ type: 'rerank_drivers', lens });
  }

  // Discharge card language switching — "Show Hindi patient discharge card".
  const langMatch = /\b(hindi|punjabi|gujarati|french|english)\b/i.exec(text);
  if (/\b(show|open|view|see|display|switch to)\b/i.test(text) && /\b(discharge|patient card|card|sheet)\b/i.test(text)) {
    const langMap: Record<string, 'en' | 'hi' | 'pa' | 'gu' | 'fr'> = {
      hindi: 'hi',
      punjabi: 'pa',
      gujarati: 'gu',
      french: 'fr',
      english: 'en',
    };
    actions.push({ type: 'show_discharge', language: langMap[langMatch?.[1].toLowerCase() ?? 'english'] ?? 'en' });
  }

  if (actions.length > 0) return actions;

  // Nothing matched — route the transcript to grounded clinical Q&A so every
  // command always does something meaningful ("Can she safely stay on linagliptin?").
  return [{ type: 'ask_clinical', question: text }];
}

/** Local intent result (Demo Snapshot mode — always succeeds). */
export function localVoiceResult(transcript: string): VoiceCommandResult {
  return {
    transcript,
    actions: parseVoiceCommandLocal(transcript),
    models: ['command-a-plus-05-2026'],
    mode: 'demo',
  };
}

// ---------------------------------------------------------------------------
// Guided-mode act routing (DESIGN_SPEC_V2 §6.4 — pinned, 0-indexed, shifted +1
// for the Act 0 Live Intake opener):
//   rerank_drivers → Act 3 (index 2) · lever toggles / set_glargine → Act 4
//   (index 3) · show_discharge → Act 5 (index 4) · ask_clinical → stays on the
//   current act (the shell shows the answer as a toast).
// ---------------------------------------------------------------------------

export function routeVoiceActionToAct(action: VoiceAction): number | null {
  switch (action.type) {
    case 'rerank_drivers':
      return 2;
    case 'toggle_lever':
    case 'set_glargine':
      return 3;
    case 'show_discharge':
      return 4;
    case 'ask_clinical':
      return null;
  }
}

/** Short human summary of an applied action — feeds the clinical toast. */
export function voiceActionSummary(action: VoiceAction): string {  switch (action.type) {
    case 'toggle_lever': {
      const names: Record<string, string> = {
        hold_metformin: 'metformin',
        hold_empagliflozin: 'empagliflozin',
        hold_sulfonylurea: 'sulfonylurea',
        q4h_poct_monitoring: 'q4h POCT',
      };
      const name = names[action.lever] ?? action.lever;
      if (action.lever === 'q4h_poct_monitoring') return action.value ? 'Start q4h POCT monitoring' : 'Stop q4h POCT';
      return action.value ? `Hold ${name}` : `Resume ${name}`;
    }
    case 'set_glargine':
      return `Glargine → ${action.units} U`;
    case 'rerank_drivers': {
      const lenses: Record<string, string> = {
        modifiable: 'Modifiable',
        renal: 'Renal/AKI',
        overnight: 'Overnight',
        custom: 'Custom focus',
      };
      return `Rerank drivers — ${lenses[action.lens] ?? action.lens} lens${action.query ? ` · "${action.query}"` : ''}`;
    }
    case 'show_discharge': {
      const langs: Record<string, string> = { en: 'English', hi: 'Hindi', pa: 'Punjabi', gu: 'Gujarati', fr: 'French' };
      return `Discharge card · ${langs[action.language] ?? action.language}`;
    }
    case 'ask_clinical':
      return `Ask Suraksha: "${action.question.length > 48 ? action.question.slice(0, 45) + '…' : action.question}"`;
  }
}

// ---------------------------------------------------------------------------
// Local Rerank v5.0 — instant semantic fallback for the Clinical Lens control.
// Same contract the live /api/rerank-drivers endpoint will serve.
// ---------------------------------------------------------------------------

const RENAL_PATTERN = /egfr|creatinine|renal|kidney|\bcr\b|\baki\b|\bckd\b/i;
const OVERNIGHT_PATTERN = /0[–-]8h|overnight|night|nocturnal|glargine|basal insulin|intake/i;

// Crisp 4–7 word tags — one unique tag per driver, never the same sentence
// repeated on three rows. Patterns must match BOTH the live backend's Stage-1
// feature names and the shortened demo-snapshot labels.
const FEATURE_RATIONALE: { pattern: RegExp; rationale: string }[] = [
  { pattern: /egfr/i, rationale: 'Insulin clearance tracks eGFR.' },
  { pattern: /creatinine/i, rationale: 'Rising Cr = falling insulin clearance.' },
  { pattern: /sulfonylurea|glimepiride/i, rationale: 'Holdable now — highest CKD risk.' },
  { pattern: /glargine|basal insulin/i, rationale: 'Dose directly reducible tonight.' },
  { pattern: /glucose|0[–-]8h|nadir/i, rationale: 'Glucose nadir already low.' },
  { pattern: /po intake|intake|npo/i, rationale: 'No carb buffer under fixed doses.' },
  { pattern: /stress hyperglycemia|\bshr\b|relative hypoglycemia/i, rationale: 'Far below chronic set-point.' },
  { pattern: /hba1c/i, rationale: 'Sets the glucose set-point.' },
  { pattern: /linagliptin|dpp/i, rationale: 'DPP-4i — low intrinsic hypo risk.' },
  { pattern: /metformin/i, rationale: 'Hypo rare; hold is renal-driven.' },
];

const LENS_DEFAULT_RATIONALE: Record<RerankLens, string> = {
  ml: 'SHAP magnitude — model default.',
  modifiable: 'A bedside lever exists.',
  renal: 'Ranked by renal drug clearance.',
  overnight: 'Ranked for the 8–24h window.',
  custom: 'Semantic match to your query.',
};

function rationaleFor(d: ShapDriver, lens: RerankLens, query?: string): string {
  const known = FEATURE_RATIONALE.find((f) => f.pattern.test(d.feature));
  if (lens === 'custom' && query) return `${known?.rationale ?? LENS_DEFAULT_RATIONALE.custom} · "${query}"`;
  return known?.rationale ?? LENS_DEFAULT_RATIONALE[lens];
}

/** Instant local rerank — deterministic relevance over the driver text. */
export function localRerankDrivers(drivers: ShapDriver[], lens: RerankLens, query?: string): RerankResult {
  const absC = (d: ShapDriver): number => Math.abs(d.contribution);
  // +risk (red) ALWAYS ranks above -risk (green) — then by |SHAP| magnitude
  // (P0 ranking fix): a protective driver never outranks a risk driver it
  // merely happens to beat on absolute contribution.
  const byC = (a: ShapDriver, b: ShapDriver): number => {
    const aPos = a.contribution > 0 ? 1 : 0;
    const bPos = b.contribution > 0 ? 1 : 0;
    if (aPos !== bPos) return bPos - aPos; // +risk ALWAYS above -risk
    return absC(b) - absC(a);
  };

  let sorted = [...drivers];
  if (lens === 'ml') {
    sorted.sort(byC);
  } else if (lens === 'modifiable') {
    sorted.sort((a, b) => {
      const am = a.modifiable ? 1 : 0;
      const bm = b.modifiable ? 1 : 0;
      return bm - am || byC(a, b);
    });
  } else if (lens === 'renal' || lens === 'overnight') {
    const pattern = lens === 'renal' ? RENAL_PATTERN : OVERNIGHT_PATTERN;
    sorted.sort((a, b) => {
      const am = pattern.test(a.feature) ? 1 : 0;
      const bm = pattern.test(b.feature) ? 1 : 0;
      return bm - am || byC(a, b);
    });
  } else {
    // custom focus — keyword overlap between the query and the driver text.
    const terms = (query ?? '').toLowerCase().split(/\s+/).filter((t) => t.length > 2);
    const overlap = (d: ShapDriver): number => {
      if (terms.length === 0) return 0;
      const hay = `${d.feature} ${d.value_si} ${d.cohort_ref}`.toLowerCase();
      return terms.filter((t) => hay.includes(t)).length / terms.length;
    };
    sorted.sort((a, b) => overlap(b) - overlap(a) || byC(a, b));
  }

  const relevanceFor = (d: ShapDriver, rank: number): number => {
    const maxAbs = Math.max(...drivers.map(absC), 1);
    const mag = absC(d) / maxAbs; // 0..1 magnitude inside the tornado
    if (lens === 'ml') return 0; // ML SHAP lens shows no rerank pill
    if (lens === 'custom') {
      const terms = (query ?? '').toLowerCase().split(/\s+/).filter((t) => t.length > 2);
      const hay = `${d.feature} ${d.value_si} ${d.cohort_ref}`.toLowerCase();
      const ov = terms.length ? terms.filter((t) => hay.includes(t)).length / terms.length : 0;
      return Math.round((0.55 + 0.4 * ov + 0.05 * mag) * 100) / 100;
    }
    const top = sorted[0];
    const inFocus =
      lens === 'modifiable'
        ? d.modifiable
        : lens === 'renal'
          ? RENAL_PATTERN.test(d.feature)
          : OVERNIGHT_PATTERN.test(d.feature);
    const base = inFocus ? 0.9 : 0.42;
    const focusBoost = inFocus ? 0.04 * mag : 0.06 * mag;
    const rankDecay = top === d ? 0 : Math.min(0.04, rank * 0.008);
    return Math.round(Math.max(0.3, Math.min(0.98, base + focusBoost - rankDecay)) * 100) / 100;
  };

  const order: RerankEntry[] = sorted.map((d, i) => ({
    feature: d.feature,
    relevance: relevanceFor(d, i),
    rationale: rationaleFor(d, lens, query),
  }));

  return { lens, order, model: 'rerank-v5.0-pro' };
}
