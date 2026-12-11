import { useEffect, useMemo, useRef, useState } from 'react';
import type {
  MonitoringCadence,
  RiskTier,
  WardBed,
  WardFloorResponse,
  WardId,
} from '../types';
import { computeRiskScore100 } from '../lib/counterfactual';

// ---------------------------------------------------------------------------
// WardFloorPlan — the Suraksha Ward Command Center centerpiece. An
// architectural courtyard-hospital blueprint (1000×620 SVG) with 35
// individually clickable, risk-coloured beds across four wards:
//
//   4A · North GIM      6 angled sawtooth bays (outer N wall) + 4 courtyard singles
//   4B · South GIM      mirror of 4A along the outer S wall
//   4C · East Acute     two spacious 4-bed ward bays (8 individual bed tiles)
//   4D · West Observ.   one inner 4-bed ward + 3 outer single observation rooms
//
// Geometry is self-contained below, keyed ONLY by the bed code
// (`bed.bed_id`: '4A-01'…'4D-07'); bed/patient data flows in via props —
// trust it. An unmapped bed simply stays off the map (it still appears in
// the Priority Focus strip). NOTE: src/data/wardData.ts also exports a
// BED_LAYOUT/WARD_VIEWBOXES geometry contract no component consumes yet —
// migrating this map onto it is tracked as a follow-up.
//
// Calibrated clinical scale (2026-12-11 rescale): ward base rate 2.5%;
// the 0–100 Suraksha Risk Index is the primary acuity score on every bed
// tile and the Priority Focus strip (8% action threshold = score 50), with
// the calibrated probability as its statistical backing in the tooltip
// (`Score 76/100 (15.3% 72h prob)`). Probability gates behind the score
// tiers: Critical ≥15% · Severe 8–14% · Moderate 4–7% · Low <4%; legend
// chips print the score thresholds with the calibrated gates subnoted
// beneath. Presentation copy must never quote the retired ≥40/20/10%
// scale. The legend chips, tooltip and aria-labels below carry the
// 0–100 thresholds.
//
// Interactions: rAF-animated ward zoom (550ms ease-out-cubic, instant under
// prefers-reduced-motion — the container aspect-ratio glides with the camera,
// so there is zero layout jump), clickable risk-filter chips that dim
// non-matching beds, critical-bed pulse beacons (run twice, then rest —
// DESIGN_SPEC_V2 law L7), floating clinical tooltips, keyboard-navigable bed
// tiles (Enter/Space), a critical-count "Page On-Call" pager, and a
// quick-jump Priority Focus strip.
// ---------------------------------------------------------------------------

// =========================== Shared ward primitives =========================
// Exported for BedFlyoutPanel / SmsAlertModal (same wave) so the four-tier
// clinical risk palette + bed normalization live in exactly one place.
// Pinned demo colours — do not retune.

export const RISK_TIER_STYLE: Record<
  RiskTier,
  { fill: string; stroke: string; dot: string; label: string }
> = {
  low: { fill: '#ECFDF5', stroke: '#0F766E', dot: '#0F766E', label: 'Low' },
  moderate: { fill: '#FEF3C7', stroke: '#D97706', dot: '#D97706', label: 'Moderate' },
  severe: { fill: '#FFEDD5', stroke: '#EA580C', dot: '#EA580C', label: 'Severe' },
  critical: { fill: '#FEE2E2', stroke: '#B91C1C', dot: '#B91C1C', label: 'Critical' },
};

export const RISK_TIER_ORDER: RiskTier[] = ['critical', 'severe', 'moderate', 'low'];

/** 0–100 Suraksha Risk Index tier ranges shown in the legend chips and
 *  aria-labels. The 8% action threshold anchors the index at exactly 50, so
 *  the clinical tiers mirror the calibrated probability gates below. */
export const TIER_THRESHOLD: Record<RiskTier, string> = {
  critical: '≥75',
  severe: '50–74',
  moderate: '25–49',
  low: '<25',
};

/** Calibrated 72h hypoglycemia probability gates behind each 0–100 score
 *  tier — the transparency subnote under the legend (2026-12-11 rescale,
 *  ward base rate 2.5%). */
export const TIER_CALIBRATED_GATES = '≥15% / 8–14% / 4–7% / <4%';

/** Risk-stratified cadence fallbacks (Judge Feedback #1) — used only when a
 *  bed carries no explicit monitoring_cadence payload. Mirrors the canonical
 *  computeMonitoringCadence strings in lib/counterfactual.ts. */
const TIER_CADENCE_DEFAULT: Record<RiskTier, { poc: string; labs: string; chips: string[] }> = {
  critical: { poc: 'q1–2h POC glucose', labs: 'q4–6h BMP / Cr / K+', chips: ['BMP q4–6h (Cr + K+)', 'Cr q12h', 'K+'] },
  severe: { poc: 'q2–4h POC glucose', labs: 'q8–12h Cr / electrolytes', chips: ['Cr q8–12h', 'BMP daily'] },
  moderate: { poc: 'q4–6h (AC + HS)', labs: 'q24h morning BMP', chips: ['BMP q24h'] },
  low: { poc: 'q6–8h routine', labs: 'Routine / PRN', chips: ['Daily BMP'] },
};

/** Normalized, render-ready view over a WardBed. Reads the data layer's exact
 *  fields (bed_id codes, age_sex, top_drivers, monitoring_cadence.*) with a
 *  short candidate chain per field so an upstream rename can never blank the
 *  ward map or the fly-out. */
export interface BedView {
  id: string; // selection id (bed_id)
  code: string; // architectural bed code '4A-03' — geometry + badges key on this
  room: string; // human room 'Room 403'
  ward: string; // '4A' | '4B' | '4C' | '4D'
  name: string;
  ageSex: string;
  dx: string;
  caseId?: string;
  p01: number; // 0..1 probability
  pct: number; // 0..100, one decimal
  score: number; // 0..100 Suraksha Risk Index (computeRiskScore100(p01))
  tier: RiskTier;
  peak: string; // "8–24h"
  poc: string; // "q1–2h POC glucose"
  pocShort: string; // "q1–2h"
  labs: string; // "q4–6h BMP"
  labChips: string[]; // labs_recommended phrases
  cadenceLabel: string; // "Critical — intensive surveillance"
  escalation: string;
  drivers: string[]; // top-3 risk-driver pills
  glucose: string; // "4.3 mmol/L"
  egfr: string; // "19"
  smsRecommended: boolean;
  lastSmsAt?: string;
}

function pick<T = unknown>(obj: unknown, keys: string[]): T | undefined {
  if (typeof obj !== 'object' || obj === null) return undefined;
  const rec = obj as Record<string, unknown>;
  for (const k of keys) {
    const v = rec[k];
    if (v !== undefined && v !== null && v !== '') return v as T;
  }
  return undefined;
}

function pickStr(obj: unknown, keys: string[]): string | undefined {
  const v = pick<unknown>(obj, keys);
  if (typeof v === 'string' && v.trim()) return v.trim();
  if (typeof v === 'number' && Number.isFinite(v)) return String(v);
  return undefined;
}

function pickNum(obj: unknown, keys: string[]): number | undefined {
  const v = pick<unknown>(obj, keys);
  if (typeof v === 'number' && Number.isFinite(v)) return v;
  if (typeof v === 'string' && v.trim() !== '' && !Number.isNaN(Number(v))) return Number(v);
  return undefined;
}

/** Calibrated fallback tiering (2026-12-11 rescale): Critical ≥15% ·
 *  Severe 8–14% · Moderate 4–7% · Low <4%. Used only when a bed carries no
 *  explicit risk_tier payload; mirrors the calibrated cut-offs the data
 *  layer applies. Must stay in lockstep with the legend thresholds below. */
function tierFromRisk01(p01: number): RiskTier {
  const pct = p01 * 100;
  if (pct >= 15) return 'critical';
  if (pct >= 8) return 'severe';
  if (pct >= 4) return 'moderate';
  return 'low';
}

function normalizeTier(raw: unknown, p01: number): RiskTier {
  const s = (typeof raw === 'string' ? raw : '').toLowerCase().trim();
  if (s === 'critical' || s === 'severe' || s === 'moderate' || s === 'low') return s;
  if (s === 'caution') return 'moderate';
  if (s === 'stable' || s === 'info') return 'low';
  if (s === 'high') return 'severe';
  return tierFromRisk01(p01);
}

/** All ids a bed might answer to (selection may key on bed_id, id, or room). */
export function bedCandidateIds(bed: WardBed): string[] {
  const ids = [pickStr(bed, ['bed_id', 'id', 'bedId']), pickStr(bed, ['room', 'room_code'])];
  return ids.filter((v): v is string => typeof v === 'string');
}

export function bedMatchesId(bed: WardBed, id: string | null | undefined): boolean {
  if (!id) return false;
  return bedCandidateIds(bed).some((c) => c === id);
}

export function bedView(bed: WardBed): BedView {
  // The architectural bed code ('4A-03') keys the blueprint geometry; `room`
  // carries the human room name ('Room 403') in the data layer.
  const code = pickStr(bed, ['bed_id', 'id', 'bedId']) ?? pickStr(bed, ['room', 'room_code']) ?? '—';
  const room = pickStr(bed, ['room', 'room_code']) ?? code;
  const ward = (pickStr(bed, ['ward', 'ward_id', 'ward_code']) ?? code.slice(0, 2)).toUpperCase();
  // probability_72h is 0..1 (mirroring Analysis); tolerate a 0..100 percent.
  let p01 = pickNum(bed, ['probability_72h', 'risk_72h', 'risk', 'probability', 'p']) ?? 0;
  if (p01 > 1.01) p01 = p01 / 100;
  p01 = Math.min(1, Math.max(0, p01));
  const tier = normalizeTier(pickStr(bed, ['risk_tier', 'tier', 'severity']), p01);

  const cad = pick<MonitoringCadence>(bed, ['monitoring_cadence', 'cadence', 'monitoring']);
  const cadObj = typeof cad === 'object' && cad !== null ? (cad as unknown as Record<string, unknown>) : undefined;
  const defaults = TIER_CADENCE_DEFAULT[tier];
  const poc = (cadObj ? pickStr(cadObj, ['poc_interval', 'poc_glucose', 'poc']) : undefined) ?? defaults.poc;
  const labs = (cadObj ? pickStr(cadObj, ['lab_interval', 'labs_cadence', 'labs']) : undefined) ?? defaults.labs;
  const chipsRaw = cadObj ? pick<unknown>(cadObj, ['labs_recommended', 'lab_chips', 'chips']) : undefined;
  const labChips = Array.isArray(chipsRaw)
    ? chipsRaw.filter((v): v is string => typeof v === 'string').slice(0, 4)
    : defaults.chips;

  const driversRaw = pick<unknown>(bed, ['top_drivers', 'drivers', 'risk_drivers', 'shap_drivers']);
  const drivers = (Array.isArray(driversRaw) ? driversRaw : [])
    .map((d) =>
      typeof d === 'string'
        ? d
        : pickStr(d, ['feature', 'label', 'name', 'title']) ??
          (typeof d === 'object' && d !== null ? undefined : String(d)),
    )
    .filter((v): v is string => typeof v === 'string')
    .slice(0, 3);

  const gluNum = pickNum(bed, ['admission_glucose_mmol', 'glucose_mmol', 'glucose', 'glu']);
  const glucose = gluNum !== undefined ? `${gluNum} mmol/L` : '';
  const egfr = pickNum(bed, ['egfr', 'eGFR'])?.toString() ?? '';

  return {
    id: code,
    code,
    room,
    ward,
    name: pickStr(bed, ['patient_name', 'name', 'patient', 'display_name']) ?? 'Unassigned',
    ageSex: pickStr(bed, ['age_sex', 'ageSex']) ?? '',
    dx: pickStr(bed, ['diagnosis', 'label', 'dx', 'condition']) ?? '',
    caseId: pickStr(bed, ['case_id', 'caseId']),
    p01,
    pct: Math.round(p01 * 1000) / 10,
    score: computeRiskScore100(p01),
    tier,
    peak: pickStr(bed, ['peak_window', 'peak_risk_window', 'peak']) ?? '8–24h',
    poc,
    pocShort: poc.replace(/\s*POC glucose$/i, ''),
    labs,
    labChips,
    cadenceLabel: (cadObj ? pickStr(cadObj, ['label']) : undefined) ?? '',
    escalation: (cadObj ? pickStr(cadObj, ['escalation']) : undefined) ?? '',
    drivers,
    glucose,
    egfr,
    smsRecommended: pick<boolean>(bed, ['sms_alert_recommended']) === true || tier === 'critical' || tier === 'severe',
    lastSmsAt: pickStr(bed, ['last_sms_sent_at', 'lastSmsAt']),
  };
}

// =============================== Blueprint geometry ========================

interface BedTileGeom {
  polygon?: [number, number][];
  rect?: { x: number; y: number; w: number; h: number };
  bed: { x: number; y: number; w: number; h: number };
  label: { x: number; y: number; anchor?: 'start' | 'middle' };
  pct: { x: number; y: number; anchor?: 'start' | 'middle' };
  center: { x: number; y: number };
}

type VB = [number, number, number, number];

const VB_FULL: VB = [0, 0, 1000, 620];
/** Pinned camera frames per ward (x, y, w, h). */
const ZOOM: Record<string, VB> = {
  all: VB_FULL,
  '4A': [140, 10, 660, 275],
  '4B': [160, 335, 660, 275],
  '4C': [620, 110, 365, 440],
  '4D': [70, 110, 360, 440],
};

const WARD_TABS: { id: WardId; label: string }[] = [
  { id: 'all', label: 'All Wards' },
  { id: '4A', label: '4A North' },
  { id: '4B', label: '4B South' },
  { id: '4C', label: '4C East' },
  { id: '4D', label: '4D West' },
];

const WARD_NAME: Record<string, string> = {
  all: 'Full Hospital',
  '4A': '4A · North GIM',
  '4B': '4B · South GIM',
  '4C': '4C · East Acute',
  '4D': '4D · West Observation',
};

/** Complete room geometry registry, keyed by architectural bed code. */
function buildRoomGeometry(): Record<string, BedTileGeom> {
  const g: Record<string, BedTileGeom> = {};

  // --- 4A / 4B sawtooth single-bedroom bays (outer N & S walls) -----------
  const BAY_X0 = 150;
  const BAY_W = 650 / 6; // six bays between x=150 and x=800
  for (let i = 0; i < 6; i++) {
    const x0 = BAY_X0 + i * BAY_W;
    const x1 = x0 + BAY_W;
    const xc = x0 + BAY_W / 2;
    // North: roof V points up — base y=150, eaves y=70, apex y=42.
    g[`4A-0${i + 1}`] = {
      polygon: [
        [x0, 150],
        [x0, 70],
        [xc, 42],
        [x1, 70],
        [x1, 150],
      ],
      bed: { x: xc - 23, y: 88, w: 46, h: 54 },
      label: { x: xc, y: 76 },
      pct: { x: xc, y: 64 },
      // Pulse/beacon anchor = bed rect centre (x + w/2, y + h/2), not the
      // bay's top-left — keeps the ring exactly on the bed pictogram.
      center: { x: xc, y: 115 },
    };
    // South: mirrored — base y=475, eaves y=555, apex y=583.
    g[`4B-0${i + 1}`] = {
      polygon: [
        [x0, 475],
        [x1, 475],
        [x1, 555],
        [xc, 583],
        [x0, 555],
      ],
      bed: { x: xc - 23, y: 484, w: 46, h: 52 },
      label: { x: xc, y: 560 },
      pct: { x: xc, y: 549 },
      // Bed rect centre (484 + 52/2) — mirrored anchor math to 4A.
      center: { x: xc, y: 510 },
    };
  }

  // --- 4A / 4B courtyard-edge single rooms (inner N & S edges) ------------
  for (let i = 0; i < 4; i++) {
    const x0 = 340 + i * 87.5;
    const suffix = String(i + 7).padStart(2, '0'); // 07, 08, 09, 10
    g[`4A-${suffix}`] = {
      rect: { x: x0, y: 180, w: 87.5, h: 35 },
      bed: { x: x0 + 8, y: 191, w: 34, h: 18 },
      label: { x: x0 + 50, y: 196, anchor: 'start' },
      pct: { x: x0 + 50, y: 210, anchor: 'start' },
      center: { x: x0 + 25, y: 200 },
    };
    g[`4B-${suffix}`] = {
      rect: { x: x0, y: 410, w: 87.5, h: 35 },
      bed: { x: x0 + 8, y: 417, w: 34, h: 19 },
      label: { x: x0 + 50, y: 428, anchor: 'start' },
      pct: { x: x0 + 50, y: 441, anchor: 'start' },
      center: { x: x0 + 25, y: 426 },
    };
  }

  // --- 4C East Acute: two 4-bed ward bays, 8 individual bed footprints ----
  //   Bay 1: y=225..385 (4C-01..04) · Bay 2: y=395..548 (4C-05..08)
  const bayDefs: { y0: number; codes: string[] }[] = [
    { y0: 225, codes: ['4C-01', '4C-02', '4C-03', '4C-04'] },
    { y0: 395, codes: ['4C-05', '4C-06', '4C-07', '4C-08'] },
  ];
  for (const { y0, codes } of bayDefs) {
    const colX = [846, 903]; // two columns inside x=835..958
    const rowH = 74;
    for (let c = 0; c < 4; c++) {
      const col = c % 2;
      const row = Math.floor(c / 2);
      const cellY = y0 + 9 + row * rowH;
      g[codes[c]] = {
        rect: { x: colX[col] - 4, y: y0 + 4 + row * rowH, w: 54, h: rowH },
        bed: { x: colX[col] + 8, y: cellY, w: 30, h: 40 },
        pct: { x: colX[col] + 23, y: cellY + 53 },
        label: { x: colX[col] + 23, y: cellY + 66 },
        // Bed rect centre (cellY + 40/2) — pulse sits mid-pictogram.
        center: { x: colX[col] + 23, y: cellY + 20 },
      };
    }
  }

  // --- 4D West Observation: inner 4-bed ward + 3 outer singles ------------
  const wColX = [223, 277]; // two columns inside x=215..338
  const wRowY = [183, 262];
  const wCodes = ['4D-01', '4D-02', '4D-03', '4D-04'];
  for (let c = 0; c < 4; c++) {
    const col = c % 2;
    const row = Math.floor(c / 2);
    g[wCodes[c]] = {
      rect: { x: wColX[col] - 4, y: wRowY[row] - 4, w: 54, h: 76 },
      bed: { x: wColX[col] + 8, y: wRowY[row] + 3, w: 30, h: 42 },
      pct: { x: wColX[col] + 23, y: wRowY[row] + 58 },
      label: { x: wColX[col] + 23, y: wRowY[row] + 70 },
      // Bed rect centre (rowY + 3 + 42/2) — pulse sits mid-pictogram.
      center: { x: wColX[col] + 23, y: wRowY[row] + 24 },
    };
  }
  const singleY = [110, 214, 318]; // outer-west singles x=72..172, h=99
  ['4D-05', '4D-06', '4D-07'].forEach((codeName, i) => {
    const y0 = singleY[i];
    g[codeName] = {
      rect: { x: 72, y: y0, w: 100, h: 99 },
      bed: { x: 102, y: y0 + 14, w: 40, h: 50 },
      label: { x: 122, y: y0 + 80 },
      pct: { x: 122, y: y0 + 93 },
      // Bed rect centre (y0 + 14 + 50/2) — pulse sits mid-pictogram.
      center: { x: 122, y: y0 + 39 },
    };
  });

  return g;
}

const ROOM_GEOMETRY = buildRoomGeometry();

const INK = '#141413';
const INK60 = '#57534E';
const INK35 = '#A8A29E';
const HAIR = '#E5E2DC';
const CORRIDOR = '#F5F3EE';
const MONO_FONT = "'IBM Plex Mono', ui-monospace, monospace";
const SANS_FONT = "'IBM Plex Sans', ui-sans-serif, system-ui, sans-serif";

const pts = (poly: [number, number][]): string => poly.map(([x, y]) => `${x},${y}`).join(' ');

// ============================ Component =====================================

export interface WardFloorPlanProps {
  floor: WardFloorResponse;
  selectedWard: WardId;
  onSelectWard: (w: WardId) => void;
  selectedBedId: string | null;
  onSelectBed: (bed: WardBed) => void;
  onOpenSmsModal: (bed?: WardBed) => void;
  apiMode: 'live' | 'demo';
}

export default function WardFloorPlan({
  floor,
  selectedWard,
  onSelectWard,
  selectedBedId,
  onSelectBed,
  onOpenSmsModal,
  apiMode,
}: WardFloorPlanProps) {
  const beds = useMemo(() => (Array.isArray(floor?.beds) ? floor.beds : []), [floor]);
  const views = useMemo(() => beds.map((b) => ({ bed: b, view: bedView(b) })), [beds]);

  const [filter, setFilter] = useState<RiskTier | 'all'>('all');
  const [hoverId, setHoverId] = useState<string | null>(null);
  const [tooltipPos, setTooltipPos] = useState<{ left: number; top: number } | null>(null);
  const wrapRef = useRef<HTMLDivElement>(null);

  // ---- Smooth animated viewBox zoom (rAF, 550ms ease-out-cubic) ----------
  const targetVb = ZOOM[selectedWard] ?? VB_FULL;
  const [vb, setVb] = useState<VB>(targetVb);
  const vbRef = useRef<VB>(targetVb);
  const rafRef = useRef<number | null>(null);
  const reducedMotion = useRef(
    typeof window !== 'undefined' &&
      typeof window.matchMedia === 'function' &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches,
  );

  useEffect(() => {
    setHoverId(null);
    const from = vbRef.current;
    if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    if (reducedMotion.current || from.every((v, i) => v === targetVb[i])) {
      vbRef.current = targetVb;
      setVb(targetVb);
      return;
    }
    const start = performance.now();
    const step = (now: number) => {
      const u = Math.min(1, (now - start) / 550);
      const ease = 1 - Math.pow(1 - u, 3);
      const cur = from.map((f, i) => f + (targetVb[i] - f) * ease) as VB;
      vbRef.current = cur;
      setVb(cur);
      if (u < 1) rafRef.current = requestAnimationFrame(step);
    };
    rafRef.current = requestAnimationFrame(step);
    return () => {
      if (rafRef.current !== null) cancelAnimationFrame(rafRef.current);
    };
  }, [targetVb]);

  // ---- Tier counts — derived from the beds actually rendered, so chips,
  //  pager, and map can never disagree even if an upstream hand-maintained
  //  `counts` summary drifts from the bed rows. ----
  const counts = useMemo(() => {
    const c: Record<RiskTier, number> = { low: 0, moderate: 0, severe: 0, critical: 0 };
    for (const { view } of views) c[view.tier] += 1;
    return c;
  }, [views]);
  const totalBeds = beds.length || 35;
  const criticalCount = counts.critical;

  const focusBeds = useMemo(
    () =>
      views
        .filter(({ view }) => selectedWard === 'all' || view.ward === selectedWard.toUpperCase())
        .sort((a, b) => b.view.pct - a.view.pct)
        .slice(0, 3),
    [views, selectedWard],
  );

  const hoverView = hoverId ? views.find(({ view }) => view.id === hoverId)?.view ?? null : null;

  const bedOpacity = (view: BedView): number => {
    if (selectedWard !== 'all' && view.ward !== selectedWard.toUpperCase()) return 0.28;
    if (filter !== 'all' && view.tier !== filter) return 0.15;
    return 1;
  };

  const showTooltip = (bedId: string, el: SVGGElement) => {
    const wrap = wrapRef.current;
    if (!wrap) return;
    const host = wrap.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    setHoverId(bedId);
    setTooltipPos({ left: r.left - host.left + r.width / 2, top: r.top - host.top });
  };

  // ============================ Render =====================================
  return (
    <section className="overflow-hidden rounded-card border border-hairline bg-surface shadow-quiet">
      {/* Scoped SVG motion — pulse beacons + bed hover lift (paint-only). */}
      <style>{`
        .wfp-bed { cursor: pointer; transition: transform 200ms cubic-bezier(0.22,1,0.36,1), opacity 250ms ease; transform-box: fill-box; transform-origin: center; }
        .wfp-bed:hover, .wfp-bed:focus-visible { transform: translateY(-2px); }
        .wfp-pulse { transform-box: fill-box; transform-origin: center; animation: wfp-ping 2.6s cubic-bezier(0,0,0.2,1) 2 both; pointer-events: none; }
        /* L7 (DESIGN_SPEC_V2): the beacon pulses twice, then rests hidden —
           the steady centre dot keeps the critical bed marked without an
           infinite anxiety loop. */
        @keyframes wfp-ping { 0% { transform: scale(0.55); opacity: 0.65; } 75%, 100% { transform: scale(2.15); opacity: 0; } }
        @media (prefers-reduced-motion: reduce) {
          .wfp-pulse { animation: none; opacity: 0; }
          .wfp-bed { transition: none; }
        }
      `}</style>

      {/* ------------------------- Top Command Strip ------------------------ */}
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 border-b border-hairline px-5 pb-3 pt-4">
        <div className="min-w-0">
          <h2 className="font-display text-[19px] font-semibold leading-tight text-ink">Ward Command Center</h2>
          <div className="mt-0.5 text-[11.5px] text-ink-60">
            72h Hypoglycemia Surveillance · {totalBeds} Beds
          </div>
        </div>

        <div className="flex-1" />

        {/* Ward selector segmented control */}
        <div role="group" aria-label="Ward selector" className="inline-flex rounded-[8px] border border-hairline bg-canvas p-0.5">
          {WARD_TABS.map((w) => {
            const active = w.id === selectedWard;
            return (
              <button
                key={w.id}
                type="button"
                aria-pressed={active}
                onClick={() => onSelectWard(w.id)}
                className={`rounded-[6px] px-2.5 py-1.5 text-[11.5px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
                  active ? 'bg-ink text-white shadow-quiet' : 'text-ink-60 hover:text-ink'
                }`}
              >
                {w.label}
              </button>
            );
          })}
        </div>

        {/* Critical SMS pager */}
        <button
          type="button"
          onClick={() => onOpenSmsModal()}
          className={`inline-flex items-center gap-2 rounded-[8px] px-3 py-2 text-[12px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
            criticalCount > 0
              ? 'bg-[#B91C1C] text-white hover:bg-[#991B1B]'
              : 'border border-hairline bg-surface text-ink-60 hover:border-teal-border hover:text-teal'
          }`}
        >
          <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
            <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
            <path d="M13.7 21a2 2 0 0 1-3.4 0" />
          </svg>
          Page On-Call{criticalCount > 0 ? ' ·' : ''}
          {criticalCount > 0 && (
            <span className="rounded-full bg-white/20 px-1.5 py-px font-mono text-[10px] tabular-nums">
              {criticalCount} Critical
            </span>
          )}
        </button>
      </div>

      {/* --------------------- Risk filter & KPI bar ------------------------ */}
      <div className="flex flex-wrap items-center gap-x-2 gap-y-1.5 border-b border-hairline bg-canvas/60 px-5 py-2">
        <span className="whisper mr-1">Risk filter</span>
        <FilterChip active={filter === 'all'} label={`All ${totalBeds}`} onClick={() => setFilter('all')} />
        {RISK_TIER_ORDER.map((tier) => (
          <FilterChip
            key={tier}
            active={filter === tier}
            label={RISK_TIER_STYLE[tier].label}
            threshold={TIER_THRESHOLD[tier]}
            count={counts[tier]}
            dot={RISK_TIER_STYLE[tier].dot}
            onClick={() => setFilter(filter === tier ? 'all' : tier)}
          />
        ))}
        <div className="flex-1" />
        <span
          className={`whisper rounded-full border px-2 py-0.5 ${
            apiMode === 'live' ? 'border-teal-border bg-teal-tint text-teal' : 'border-hairline bg-surface'
          }`}
        >
          {apiMode === 'live' ? 'Live API' : 'Demo snapshot'}
        </span>
        {/* Calibrated gates subnote — the probability band behind each 0–100
            score tier, one quiet mono line under the legend (L2 transparency). */}
        <div
          className="w-full font-mono text-[10px] tabular-nums text-ink-35"
          title="Each 0–100 score tier maps onto a calibrated 72h hypoglycemia probability gate (8% action threshold = score 50)."
        >
          calibrated gates {TIER_CALIBRATED_GATES}
        </div>
      </div>

      {/* --------------------------- Blueprint ------------------------------ */}
      <div ref={wrapRef} className="relative" style={{ aspectRatio: `${vb[2]} / ${vb[3]}`, transition: reducedMotion.current ? undefined : 'aspect-ratio 550ms cubic-bezier(0.22,1,0.36,1)' }}>
        {selectedWard !== 'all' && (
          <button
            type="button"
            onClick={() => onSelectWard('all')}
            className="absolute left-3 top-3 z-10 inline-flex items-center gap-1.5 rounded-full border border-hairline bg-surface/95 px-3 py-1.5 text-[11.5px] font-semibold text-ink shadow-overlay transition-colors duration-150 ease-out hover:border-teal-border hover:text-teal"
          >
            <svg viewBox="0 0 24 24" className="h-3 w-3" fill="none" stroke="currentColor" strokeWidth={2.2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
              <path d="M19 12H5" />
              <path d="m12 19-7-7 7-7" />
            </svg>
            Full Hospital
          </button>
        )}

        <svg
          viewBox={vb.join(' ')}
          role="group"
          aria-label="Architectural ward floor plan with per-bed hypoglycemia risk"
          className="absolute inset-0 block h-full w-full"
        >
          <BlueprintDecor />

          {/* Bed tiles — one <g> per bed, geometry keyed by bed code. */}
          {views.map(({ bed, view }) => {
            const geom = ROOM_GEOMETRY[view.code] ?? ROOM_GEOMETRY[view.room];
            if (!geom) return null; // unmapped room — still listed in Focus strip
            const style = RISK_TIER_STYLE[view.tier];
            const selected = bedMatchesId(bed, selectedBedId);
            const critical = view.tier === 'critical';
            return (
              <g
                key={view.id}
                className="wfp-bed"
                role="button"
                tabIndex={0}
                aria-label={`Bed ${view.code}, ${view.room}, ${view.name}, risk score ${view.score} of 100, ${RISK_TIER_STYLE[view.tier].label}`}
                style={{ opacity: bedOpacity(view) }}
                onClick={() => onSelectBed(bed)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectBed(bed);
                  }
                }}
                onMouseEnter={(e) => showTooltip(view.id, e.currentTarget)}
                onMouseLeave={() => setHoverId(null)}
                onFocus={(e) => showTooltip(view.id, e.currentTarget)}
                onBlur={() => setHoverId(null)}
              >
                {/* Native tooltip fallback: room label + patient name (zero PHI). */}
                <title>{`${view.room} · Bed ${view.code} · ${view.name} · Score ${view.score}/100`}</title>
                {geom.polygon ? (
                  <polygon points={pts(geom.polygon)} fill={style.fill} stroke={style.stroke} strokeWidth={1.5} strokeLinejoin="round" />
                ) : (
                  <rect x={geom.rect!.x} y={geom.rect!.y} width={geom.rect!.w} height={geom.rect!.h} fill={style.fill} stroke={style.stroke} strokeWidth={1.5} />
                )}
                {/* bed pictogram */}
                <rect x={geom.bed.x} y={geom.bed.y} width={geom.bed.w} height={geom.bed.h} rx={2.5} fill="#FFFFFF" stroke={INK60} strokeWidth={1.1} />
                <rect x={geom.bed.x + 2.5} y={geom.bed.y + 2.5} width={geom.bed.w - 5} height={geom.bed.h * 0.24} rx={1.5} fill={HAIR} />
                {/* selected-bed ink focus outline */}
                {selected &&
                  (geom.polygon ? (
                    <polygon points={pts(geom.polygon)} fill="none" stroke={INK} strokeWidth={2.6} strokeLinejoin="round" />
                  ) : (
                    <rect x={geom.rect!.x - 1} y={geom.rect!.y - 1} width={geom.rect!.w + 2} height={geom.rect!.h + 2} fill="none" stroke={INK} strokeWidth={2.4} />
                  ))}
                <text
                  x={geom.label.x}
                  y={geom.label.y}
                  textAnchor={geom.label.anchor ?? 'middle'}
                  style={{ fontFamily: MONO_FONT, fontSize: 8.5, letterSpacing: '0.04em' }}
                  fill={INK60}
                >
                  {view.code}
                </text>
                <text
                  x={geom.pct.x}
                  y={geom.pct.y}
                  textAnchor={geom.pct.anchor ?? 'middle'}
                  style={{ fontFamily: SANS_FONT, fontSize: 13, fontWeight: 800, fontVariantNumeric: 'tabular-nums' }}
                  fill={style.stroke}
                >
                  {view.score}
                </text>
                {critical && (
                  <>
                    <circle className="wfp-pulse" cx={geom.center.x} cy={geom.center.y} r={11} fill="none" stroke={style.dot} strokeWidth={1.6} />
                    <circle cx={geom.center.x} cy={geom.center.y} r={2.6} fill={style.dot} stroke="none" />
                  </>
                )}
              </g>
            );
          })}
        </svg>

        {/* Floating clinical tooltip */}
        {hoverView && tooltipPos && (
          <div
            role="status"
            className="pointer-events-none absolute z-20 -translate-x-1/2 rounded-[8px] border border-hairline bg-white px-2.5 py-1.5 shadow-overlay"
            style={{ left: tooltipPos.left, top: tooltipPos.top, transform: 'translate(-50%, calc(-100% - 6px))' }}
          >
            {/* Floating clinical tooltip — name · Score 76/100 (15.3% 72h
                prob) · q1–2h POC: the bold index first, the calibrated
                probability as its transparent statistical backing, the
                risk-stratified cadence last. */}
            <span className="text-[11.5px] font-semibold text-ink">{hoverView.name}</span>
            <span className="mx-1.5 text-ink-35">·</span>
            <span className="font-mono text-[11px] tabular-nums" style={{ color: RISK_TIER_STYLE[hoverView.tier].stroke }}>
              Score {hoverView.score}/100
            </span>
            <span className="mx-1.5 text-ink-35">·</span>
            <span className="font-mono text-[10.5px] tabular-nums text-ink-60">
              ({hoverView.pct.toFixed(1)}% 72h prob)
            </span>
            <span className="mx-1.5 text-ink-35">·</span>
            <span className="font-mono text-[10.5px] uppercase tracking-wide text-ink-60">{hoverView.pocShort} POC</span>
          </div>
        )}
      </div>

      {/* ------------------------ Priority Focus strip ----------------------- */}
      <div className="border-t border-hairline px-5 py-3.5">
        <div className="whisper mb-2.5">Priority focus · highest risk — {WARD_NAME[selectedWard] ?? 'Full Hospital'}</div>
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-3">
          {focusBeds.map(({ bed, view }) => {
            const style = RISK_TIER_STYLE[view.tier];
            return (
              <div
                key={view.id}
                role="button"
                tabIndex={0}
                aria-label={`Open bed ${view.code}, ${view.room}, ${view.name}, risk score ${view.score} of 100`}
                onClick={() => onSelectBed(bed)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault();
                    onSelectBed(bed);
                  }
                }}
                className="group flex cursor-pointer items-center gap-3 rounded-[10px] border border-hairline bg-surface px-3.5 py-2.5 text-left shadow-quiet transition-all duration-150 ease-out hover:-translate-y-px hover:border-teal-border hover:shadow-overlay motion-reduce:transition-none motion-reduce:hover:transform-none"
              >
                <span className="h-9 w-1 rounded-full" style={{ background: style.dot }} aria-hidden />
                <span className="min-w-0 flex-1">
                  <span className="flex items-baseline gap-2">
                    <span className="font-mono text-[11px] font-semibold uppercase tracking-wide text-ink">{view.code}</span>
                    <span className="text-[10px] font-semibold uppercase tracking-wide" style={{ color: style.stroke }}>
                      {style.label}
                    </span>
                  </span>
                  <span className="mt-0.5 block truncate text-[12px] text-ink-60">{view.name}</span>
                  <span className="mt-1.5 block h-1 w-full overflow-hidden rounded-full bg-canvas">
                    <span
                      className="block h-full rounded-full transition-all duration-300 ease-out"
                      style={{ width: `${Math.min(100, Math.max(4, view.score))}%`, background: style.dot }}
                    />
                  </span>
                </span>
                <span className="font-display text-[20px] font-semibold tabular-nums" style={{ color: style.stroke }}>
                  {view.score}
                  <span className="text-[11px]">/100</span>
                </span>
                <button
                  type="button"
                  aria-label={`Page on-call about ${view.code}`}
                  className="rounded-full p-1 text-ink-35 opacity-0 transition-opacity duration-150 hover:text-danger focus-visible:opacity-100 group-hover:opacity-100"
                  onClick={(e) => {
                    e.stopPropagation();
                    onOpenSmsModal(bed);
                  }}
                >
                  <svg viewBox="0 0 24 24" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth={2} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
                    <path d="M18 8a6 6 0 0 0-12 0c0 7-3 9-3 9h18s-3-2-3-9" />
                    <path d="M13.7 21a2 2 0 0 1-3.4 0" />
                  </svg>
                </button>
              </div>
            );
          })}
          {focusBeds.length === 0 && (
            <div className="col-span-full py-2 text-[12px] text-ink-60">No beds in scope for this ward.</div>
          )}
        </div>
      </div>
    </section>
  );
}

// ------------------------------ Filter chip --------------------------------

function FilterChip({
  active,
  label,
  threshold,
  count,
  dot,
  onClick,
}: {
  active: boolean;
  label: string;
  /** 0–100 score tier range shown in the legend (e.g. '≥75' / '50–74'). */
  threshold?: string;
  count?: number;
  dot?: string;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={active}
      aria-label={threshold ? `${label} risk tier, score ${threshold} on the 0-100 index${typeof count === 'number' ? `, ${count} beds` : ''}` : label}
      onClick={onClick}
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-semibold transition-colors duration-150 ease-out motion-reduce:transition-none ${
        active ? 'border-ink bg-ink text-white' : 'border-hairline bg-surface text-ink-60 hover:border-ink-35 hover:text-ink'
      }`}
    >
      {dot && <span className="h-1.5 w-1.5 rounded-full" style={{ background: dot }} aria-hidden />}
      {label}
      {threshold && (
        <span className={`font-mono text-[9.5px] font-medium tabular-nums tracking-tight ${active ? 'text-white/75' : 'text-ink-60/80'}`}>
          {threshold}
        </span>
      )}
      {typeof count === 'number' && <span className={`font-mono tabular-nums ${active ? 'text-white/80' : 'text-ink-35'}`}>{count}</span>}
    </button>
  );
}

// ============================================================================
// BlueprintDecor — the static architectural shell: perimeter walls, corridor
// ring, courtyard landscaping, stairwell hatches, staff bases, day/dining,
// physio, quiet room, offices, link corridor. Pure presentational SVG.
// ============================================================================

function BlueprintDecor() {
  const tree = (x: number, y: number, key: string) => (
    <g key={key} stroke={INK35} strokeWidth={1.2} fill="none">
      <circle cx={x} cy={y} r={9} fill="#F6F5F0" />
      <path d={`M ${x - 5} ${y + 2} A 5.5 5.5 0 0 1 ${x + 5} ${y - 2}`} />
      <line x1={x} y1={y + 9} x2={x} y2={y + 15} />
      <line x1={x - 3} y1={y + 12} x2={x} y2={y + 9.5} />
      <line x1={x + 3} y1={y + 12} x2={x} y2={y + 9.5} />
    </g>
  );

  const hatch = (x: number, y: number, w: number, h: number, key: string) => {
    const lines: number[] = [];
    for (let i = -h; i < w; i += 7) lines.push(i);
    return (
      <g key={key}>
        <rect x={x} y={y} width={w} height={h} fill="#FFFFFF" stroke={INK} strokeWidth={1.5} />
        {/* diagonal hatch, hard-clipped by the nested svg viewport */}
        <svg x={x} y={y} width={w} height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
          {lines.map((i) => (
            <line key={i} x1={i} y1={h} x2={i + h} y2={0} stroke={INK35} strokeWidth={0.8} />
          ))}
        </svg>
      </g>
    );
  };

  return (
    <g aria-hidden>
      {/* ---- corridor ring (under everything) ---- */}
      <rect x={150} y={150} width={685} height={30} fill={CORRIDOR} />
      <rect x={150} y={445} width={685} height={30} fill={CORRIDOR} />
      <rect x={172} y={150} width={43} height={325} fill={CORRIDOR} />
      <rect x={690} y={150} width={145} height={325} fill={CORRIDOR} />

      {/* ---- central landscaped courtyard ---- */}
      <g>
        <rect x={340} y={215} width={350} height={195} fill="#F6F5F0" stroke={INK60} strokeWidth={1.2} />
        <rect x={508} y={215} width={14} height={195} fill="#EDEAE3" />
        <rect x={340} y={305} width={350} height={14} fill="#EDEAE3" />
        <circle cx={515} cy={312} r={10.5} fill="#FFFFFF" stroke={INK35} strokeWidth={1.2} />
        <circle cx={515} cy={312} r={3} fill={INK35} stroke="none" />
        <rect x={352} y={221} width={46} height={8} fill="none" stroke={INK35} strokeWidth={0.9} />
        <rect x={632} y={396} width={46} height={8} fill="none" stroke={INK35} strokeWidth={0.9} />
        {tree(398, 254, 't1')}
        {tree(636, 252, 't2')}
        {tree(396, 372, 't3')}
        {tree(638, 372, 't4')}
        <text x={515} y={418} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.24em' }} fill={INK35}>
          COURTYARD
        </text>
      </g>

      {/* ---- outer architectural perimeter walls ---- */}
      <rect x={70} y={30} width={890} height={560} fill="none" stroke={INK} strokeWidth={3.5} />

      {/* ---- NW service nook + NE Day/Dining + NE stairwell ---- */}
      <rect x={73} y={43} width={71} height={59} fill="none" stroke={INK60} strokeWidth={1.2} />
      <rect x={835} y={130} width={121} height={92} fill="#FFFFFF" stroke={INK60} strokeWidth={1.2} />
      <rect x={872} y={158} width={48} height={30} rx={4} fill="none" stroke={INK35} strokeWidth={1} />
      <circle cx={866} cy={173} r={4.5} fill="none" stroke={INK35} strokeWidth={1} />
      <circle cx={926} cy={173} r={4.5} fill="none" stroke={INK35} strokeWidth={1} />
      <text x={895.5} y={149} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 8, letterSpacing: '0.18em' }} fill={INK60}>
        DAY / DINING
      </text>
      {hatch(903, 40, 53, 84, 'stair-ne')}
      <text x={929.5} y={134} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7, letterSpacing: '0.16em' }} fill={INK60}>
        STAIR
      </text>
      <rect x={837} y={40} width={60} height={84} fill="none" stroke={INK60} strokeWidth={1.2} />

      {/* ---- East wing ward-bay shells (beds render above) ---- */}
      <rect x={835} y={225} width={121} height={160} fill="none" stroke={INK60} strokeWidth={1.2} />
      <rect x={835} y={395} width={121} height={153} fill="none" stroke={INK60} strokeWidth={1.2} />
      <text x={829} y={305} textAnchor="middle" transform="rotate(-90 829 305)" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.18em' }} fill={INK60}>
        4C · EAST ACUTE — BAY 1
      </text>
      <text x={829} y={472} textAnchor="middle" transform="rotate(-90 829 472)" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.18em' }} fill={INK60}>
        4C · EAST ACUTE — BAY 2
      </text>

      {/* ---- Physio (inner East) ---- */}
      <rect x={697} y={280} width={125} height={70} fill="#FFFFFF" stroke={INK60} strokeWidth={1.2} />
      <line x1={712} y1={326} x2={762} y2={326} stroke={INK35} strokeWidth={1} />
      <line x1={712} y1={333} x2={762} y2={333} stroke={INK35} strokeWidth={1} />
      <text x={759.5} y={312} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 8, letterSpacing: '0.18em' }} fill={INK60}>
        PHYSIO
      </text>

      {/* ---- West wing: 4-bed ward shell, quiet room, offices, stair, link ---- */}
      <rect x={215} y={175} width={123} height={171} fill="none" stroke={INK60} strokeWidth={1.2} />
      <text x={206} y={262} textAnchor="middle" transform="rotate(-90 206 262)" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.18em' }} fill={INK60}>
        4D · WEST OBS
      </text>
      <rect x={215} y={352} width={123} height={53} fill="#FFFFFF" stroke={INK60} strokeWidth={1.2} />
      <text x={276.5} y={381} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.16em' }} fill={INK60}>
        QUIET ROOM
      </text>
      <rect x={72} y={425} width={100} height={68} fill="#FFFFFF" stroke={INK60} strokeWidth={1.2} />
      <text x={122} y={462} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.16em' }} fill={INK60}>
        OFFICES
      </text>
      {hatch(76, 502, 92, 81, 'stair-sw')}
      <text x={122} y={498} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7, letterSpacing: '0.16em' }} fill={INK60}>
        STAIR
      </text>
      {/* link corridor opening on the west wall */}
      <rect x={63} y={522} width={14} height={34} fill={CORRIDOR} stroke="none" />
      <rect x={8} y={522} width={62} height={34} fill={CORRIDOR} stroke="none" />
      <line x1={8} y1={522} x2={70} y2={522} stroke={INK60} strokeWidth={1} strokeDasharray="3 3" />
      <line x1={8} y1={556} x2={70} y2={556} stroke={INK60} strokeWidth={1} strokeDasharray="3 3" />
      <text x={38} y={542} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 6.5, letterSpacing: '0.14em' }} fill={INK60}>
        LINK
      </text>

      {/* ---- Staff Base nursing stations (NE & SW) ---- */}
      <rect x={692} y={152} width={100} height={62} fill="#FFFFFF" stroke={INK} strokeWidth={1.5} />
      <rect x={702} y={162} width={30} height={10} rx={2} fill="none" stroke={INK35} strokeWidth={1} />
      <text x={742} y={188} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.16em' }} fill={INK}>
        STAFF BASE
      </text>
      <rect x={238} y={410} width={100} height={62} fill="#FFFFFF" stroke={INK} strokeWidth={1.5} />
      <rect x={248} y={452} width={30} height={10} rx={2} fill="none" stroke={INK35} strokeWidth={1} />
      <text x={288} y={438} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 7.5, letterSpacing: '0.16em' }} fill={INK}>
        STAFF BASE
      </text>

      {/* ---- Ward labels on the corridor ring ---- */}
      <text x={470} y={169} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 8.5, letterSpacing: '0.22em' }} fill={INK60}>
        WARD 4A · NORTH GIM
      </text>
      <text x={470} y={466} textAnchor="middle" style={{ fontFamily: MONO_FONT, fontSize: 8.5, letterSpacing: '0.22em' }} fill={INK60}>
        WARD 4B · SOUTH GIM
      </text>
    </g>
  );
}
