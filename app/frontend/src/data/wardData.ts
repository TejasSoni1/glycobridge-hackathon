// ---------------------------------------------------------------------------
// Suraksha ward floor — 35-bed architectural blueprint dataset (zero PHI).
// Probabilities are on the calibrated GlucoGuard Stage 1 2.5% GIM base-rate
// scale (critical ≥15% · severe ≥8% · moderate ≥4% · low <4%), so the ward
// census is 3 critical / 3 severe / 6 moderate / 23 low. Served as the
// fallback for GET /api/ward-floor and rendered by the ward-map view on a
// 1000×620 logical canvas:
//   · North angled bays along the top      → 4A North GIM (10 single rooms)
//   · South angled bays along the bottom    → 4B South GIM (10 single rooms)
//   · East wing: two 4-bed wards + Day Room → 4C East Acute (8 beds)
//   · West wing: 4-bed ward + Staff Bases   → 4D West Observation (7 beds)
//   · Inner courtyard single bays (quiet rooms, 4D) flank the Central
//     Courtyard, which carries subtle trees.
// Every patient row is SYNTHETIC — no Health Data Nexus data, no PHI.
// ---------------------------------------------------------------------------

import type { WardBed, WardFloorResponse, WardId, WardSummary } from '../types';
import { computeMonitoringCadence } from '../lib/counterfactual';

/** Build one synthetic WardBed; cadence + tier derive from the probability. */
function bed(
  bed_id: string,
  room: string,
  ward: Exclude<WardId, 'all'>,
  patient_name: string,
  age_sex: string,
  diagnosis: string,
  probability_72h: number,
  admission_glucose_mmol: number,
  egfr: number,
  top_drivers: string[],
  opts?: { case_id?: string; last_sms_sent_at?: string },
): WardBed {
  const cadence = computeMonitoringCadence(probability_72h);
  return {
    bed_id,
    room,
    ward,
    patient_name,
    age_sex,
    diagnosis,
    case_id: opts?.case_id,
    probability_72h,
    risk_tier: cadence.tier,
    peak_window: cadence.tier === 'critical' || cadence.tier === 'severe' ? '8–24h' : cadence.tier === 'moderate' ? '24–48h' : '48–72h',
    admission_glucose_mmol,
    egfr,
    top_drivers,
    monitoring_cadence: cadence,
    sms_alert_recommended: cadence.tier === 'critical' || cadence.tier === 'severe',
    last_sms_sent_at: opts?.last_sms_sent_at,
  };
}

// ------------------------------- Ward summary --------------------------------

const wardSummaries: WardSummary[] = [
  {
    id: '4A',
    name: '4A · North GIM',
    subtitle: 'General Internal Medicine — north angled bays',
    attending: 'Dr. R. Whitfield',
    total_beds: 10,
    critical_count: 1,
    severe_count: 1,
    moderate_count: 4,
    low_count: 4,
  },
  {
    id: '4B',
    name: '4B · South GIM',
    subtitle: 'General Internal Medicine — south angled bays',
    attending: 'Dr. S. Ahuja',
    total_beds: 10,
    critical_count: 1,
    severe_count: 1,
    moderate_count: 1,
    low_count: 7,
  },
  {
    id: '4C',
    name: '4C · East Acute',
    subtitle: 'Acute step-down — two 4-bed wards + Day Room',
    attending: 'Dr. M. Osei',
    total_beds: 8,
    critical_count: 1,
    severe_count: 1,
    moderate_count: 1,
    low_count: 5,
  },
  {
    id: '4D',
    name: '4D · West Observation',
    subtitle: 'Observation ward + quiet rooms — west wing',
    attending: 'Dr. L. Fontaine',
    total_beds: 7,
    critical_count: 0,
    severe_count: 0,
    moderate_count: 0,
    low_count: 7,
  },
];

// --------------------------------- 4A North ----------------------------------

const beds4A: WardBed[] = [
  bed('4A-01', 'Room 401', '4A', 'Mr. Singh', '70M', 'CAP on CKD 3b — IV antibiotics', 0.022, 7.2, 62, ['Well-controlled T2DM', 'Regular diet', 'eGFR 62']),
  bed('4A-02', 'Room 402', '4A', 'Mrs. Kaur', '66F', 'Cellulitis — IV antibiotics', 0.066, 6.1, 48, ['Metformin × eGFR 48', 'Reduced PO intake ×1d']),
  bed('4A-03', 'Room 403', '4A', 'Mrs. Gupta', '72F', 'ADHF/AKI on CKD 5 — diuresis', 0.153, 4.3, 19, ['Basal insulin × CKD', 'eGFR < 30', 'SHR 0.53'], { case_id: 'mrs-gupta', last_sms_sent_at: '2026-12-11T07:42:00-05:00' }),
  bed('4A-04', 'Room 404', '4A', 'Mr. Gagnon', '78M', 'CHF exacerbation — IV diuresis', 0.13, 4.9, 32, ['Basal insulin × CKD', 'Poor oral intake ×2d']),
  bed('4A-05', 'Room 405', '4A', 'Mrs. Nguyen', '58F', 'AFib — rate control', 0.018, 7.9, 84, ['Admission glucose near set-point', 'No insulin/SU']),
  bed('4A-06', 'Room 406', '4A', 'Mr. Rossi', '74M', 'COPD flare — prednisone 40 mg', 0.054, 6.8, 55, ['Prednisone 40 mg', 'Metformin × eGFR 55']),
  bed('4A-07', 'Room 407', '4A', 'Mrs. Chen', '59F', 'Cellulitis — diagnostic workup', 0.027, 7.8, 68, ['Metformin monotherapy', 'Regular diet'], { case_id: 'mrs-chen' }),
  bed('4A-08', 'Room 408', '4A', 'Mr. Haddad', '63M', 'Post-ERCP observation', 0.045, 8.4, 78, ['Regular diet', 'No hypoglycemic agents']),
  bed('4A-09', 'Room 409', '4A', 'Mrs. Garcia', '81F', 'Hip fracture — post-op day 1', 0.072, 5.7, 44, ['NPO for procedure ×2', 'Basal insulin × CKD 3b']),
  bed('4A-10', 'Room 410', '4A', 'Mr. Lau', '68M', 'Elective angiogram — observation', 0.030, 7.6, 71, ['Regular diet', 'No insulin/SU']),
];

// --------------------------------- 4B South ----------------------------------

const beds4B: WardBed[] = [
  bed('4B-01', 'Room 421', '4B', 'Mr. Khan', '75M', 'AKI on CKD — volume resuscitation', 0.058, 5.2, 38, ['Sulfonylurea × AKI', 'Poor oral intake ×2d']),
  bed('4B-02', 'Room 422', '4B', 'Mr. Patel', '68M', 'AKI on CKD — transfer from Mumbai', 0.222, 4.22, 26, ['Glimepiride × AKI', 'eGFR < 30', 'SHR 0.42'], { case_id: 'mr-patel', last_sms_sent_at: '2026-12-11T07:58:00-05:00' }),
  bed('4B-03', 'Room 423', '4B', 'Mrs. Sokolova', '79F', 'Sepsis rule-out — UTI', 0.09, 4.7, 29, ['Sulfonylurea × AKI', 'eGFR < 30', 'Poor oral intake']),
  bed('4B-04', 'Room 424', '4B', 'Mr. Okafor', '60M', 'Gout flare — protocol', 0.026, 8.9, 66, ['Regular diet', 'No insulin/SU']),
  bed('4B-05', 'Room 425', '4B', 'Mrs. Dlamini', '55F', 'Migraine — observation', 0.014, 7.1, 92, ['Metformin monotherapy', 'Regular diet']),
  bed('4B-06', 'Room 426', '4B', 'Mr. Ferreira', '72M', 'GI bleed — stable, endoscopy am', 0.034, 6.4, 47, ['NPO for endoscopy', 'Metformin × eGFR 47']),
  bed('4B-07', 'Room 427', '4B', 'Mrs. Ivanova', '65F', 'Pneumonia — oral antibiotics', 0.032, 7.4, 74, ['Regular diet', 'Admission glucose near set-point']),
  bed('4B-08', 'Room 428', '4B', 'Mr. Yamamoto', '70M', 'Post-TAVI observation', 0.028, 8.1, 80, ['Regular diet', 'No hypoglycemic agents']),
  bed('4B-09', 'Room 429', '4B', 'Mrs. Adeyemi', '49F', 'Asthma — bronchodilators', 0.020, 8.6, 96, ['Regular diet', 'No insulin/SU']),
  bed('4B-10', 'Room 430', '4B', 'Mr. Dhaliwal', '77M', 'CHF — oral diuresis', 0.016, 7.8, 58, ['Regular diet', 'No insulin/SU']),
];

// ------------------------------- 4C East Acute -------------------------------

const beds4C: WardBed[] = [
  bed('4C-01', 'Room 441', '4C', 'Mrs. Ito', '76F', 'DKA resolved — basal transition', 0.11, 5.4, 41, ['Basal insulin transition', 'Reduced PO intake']),
  bed('4C-02', 'Room 441', '4C', 'Mr. Fernandez', '71M', 'Post-ICU step-down — sepsis', 0.184, 4.1, 24, ['Basal insulin × CKD', 'eGFR < 30', 'Poor oral intake ×3d']),
  bed('4C-03', 'Room 441', '4C', 'Mrs. Kowalski', '62F', 'Post-op day 2 — appendectomy', 0.024, 8.2, 77, ['Regular diet advancing', 'No insulin/SU']),
  bed('4C-04', 'Room 441', '4C', 'Mr. Ahmed', '68M', 'Hepatic encephalopathy — lactulose', 0.030, 7.7, 69, ['Regular diet', 'Metformin held on admission']),
  bed('4C-05', 'Room 442', '4C', 'Mrs. Petrova', '83F', 'Delirium — workup', 0.060, 5.9, 43, ['Age > 80 on insulin', 'Variable PO intake']),
  bed('4C-06', 'Room 442', '4C', 'Mr. Wang', '59M', 'Alcohol withdrawal — protocol', 0.026, 7.9, 82, ['Regular diet', 'No hypoglycemic agents']),
  bed('4C-07', 'Room 442', '4C', 'Mrs. Almeida', '64F', 'Pyelonephritis — IV antibiotics', 0.018, 7.3, 88, ['Regular diet', 'No insulin/SU']),
  bed('4C-08', 'Room 442', '4C', 'Mr. Novak', '73M', 'CAD — post-PCI monitoring', 0.033, 8.0, 64, ['Regular diet', 'Admission glucose near set-point']),
];

// ---------------------------- 4D West Observation ----------------------------

const beds4D: WardBed[] = [
  bed('4D-01', 'Room 461', '4D', 'Mrs. Rahimi', '61F', 'Post-cardioversion observation', 0.015, 7.5, 85, ['Regular diet', 'No insulin/SU']),
  bed('4D-02', 'Room 461', '4D', 'Mr. Sidhu', '57M', 'Endoscopy — recovery', 0.020, 8.3, 79, ['Regular diet', 'No hypoglycemic agents']),
  bed('4D-03', 'Room 461', '4D', 'Mrs. Boucher', '80F', 'Syncope — workup', 0.028, 6.9, 52, ['Age > 80', 'Metformin × eGFR 52']),
  bed('4D-04', 'Room 461', '4D', 'Mr. Igwe', '54M', 'Tilt-table test — observation', 0.012, 8.8, 90, ['Regular diet', 'No insulin/SU']),
  bed('4D-05', 'Room 462', '4D', 'Mrs. Nakamura', '69F', 'Palliative — comfort care', 0.035, 6.2, 46, ['Reduced PO intake', 'Metformin held']),
  bed('4D-06', 'Room 463', '4D', 'Mr. Vargas', '74M', 'Hospice respite — sleep restore', 0.022, 7.0, 60, ['Regular diet', 'No insulin/SU']),
  bed('4D-07', 'Room 464', '4D', 'Mrs. Osei', '66F', 'Agitation — quiet room trial', 0.030, 7.2, 57, ['Variable PO intake', 'Metformin × eGFR 57']),
];

const allBeds: WardBed[] = [...beds4A, ...beds4B, ...beds4C, ...beds4D];

/** GET /api/ward-floor fallback — the full 35-bed zero-PHI ward floor. */
export const FALLBACK_WARD_FLOOR: WardFloorResponse = {
  wards: wardSummaries,
  beds: allBeds,
  counts: {
    total: allBeds.length,
    critical: allBeds.filter((b) => b.risk_tier === 'critical').length,
    severe: allBeds.filter((b) => b.risk_tier === 'severe').length,
    moderate: allBeds.filter((b) => b.risk_tier === 'moderate').length,
    low: allBeds.filter((b) => b.risk_tier === 'low').length,
  },
};

// ---------------------------------------------------------------------------
// Blueprint geometry — 1000×620 logical canvas. WARD_VIEWBOXES is the zoom
// frame per ward (and the full floor for 'all'); BED_LAYOUT positions every
// bed plus the architectural rooms. Shapes: 'bay-n'/'bay-s' are the angled
// outer single-bay rooms (north/south), 'bay-inner-n'/'bay-inner-s' the
// courtyard-facing quiet bays, 'rect' everything else.
// ---------------------------------------------------------------------------

export const WARD_VIEWBOXES: Record<WardId, { x: number; y: number; w: number; h: number }> = {
  all: { x: 0, y: 0, w: 1000, h: 620 },
  '4A': { x: 40, y: 16, w: 920, h: 180 }, // north angled bays (y 36–176)
  '4B': { x: 40, y: 424, w: 920, h: 180 }, // south angled bays (y 444–584)
  '4C': { x: 744, y: 180, w: 240, h: 264 }, // east wing (y 196–432)
  '4D': { x: 24, y: 180, w: 392, h: 264 }, // west wing + courtyard quiet bays
};

type LayoutBox = { x: number; y: number; w: number; h: number; shape: 'bay-n' | 'bay-s' | 'bay-inner-n' | 'bay-inner-s' | 'rect' };

/** North/south bay columns share x positions: 10 bays of w=72 across 68–932. */
function bayX(i: number): number {
  return 68 + i * 88;
}

const BED_LAYOUT: Record<string, LayoutBox> = {
  // --- 4A North GIM — angled single bays along the top (Rooms 401–410) ---
  '4A-01': { x: bayX(0), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-02': { x: bayX(1), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-03': { x: bayX(2), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-04': { x: bayX(3), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-05': { x: bayX(4), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-06': { x: bayX(5), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-07': { x: bayX(6), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-08': { x: bayX(7), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-09': { x: bayX(8), y: 36, w: 72, h: 140, shape: 'bay-n' },
  '4A-10': { x: bayX(9), y: 36, w: 72, h: 140, shape: 'bay-n' },

  // --- 4B South GIM — angled single bays along the bottom (Rooms 421–430) ---
  '4B-01': { x: bayX(0), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-02': { x: bayX(1), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-03': { x: bayX(2), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-04': { x: bayX(3), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-05': { x: bayX(4), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-06': { x: bayX(5), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-07': { x: bayX(6), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-08': { x: bayX(7), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-09': { x: bayX(8), y: 444, w: 72, h: 140, shape: 'bay-s' },
  '4B-10': { x: bayX(9), y: 444, w: 72, h: 140, shape: 'bay-s' },

  // --- 4C East Acute — two 4-bed wards (Rooms 441/442) + Day Room ---
  'room-4c-a': { x: 764, y: 196, w: 200, h: 88, shape: 'rect' },
  '4C-01': { x: 772, y: 204, w: 44, h: 30, shape: 'rect' },
  '4C-02': { x: 828, y: 204, w: 44, h: 30, shape: 'rect' },
  '4C-03': { x: 772, y: 246, w: 44, h: 30, shape: 'rect' },
  '4C-04': { x: 828, y: 246, w: 44, h: 30, shape: 'rect' },
  'room-4c-b': { x: 764, y: 292, w: 200, h: 88, shape: 'rect' },
  '4C-05': { x: 772, y: 300, w: 44, h: 30, shape: 'rect' },
  '4C-06': { x: 828, y: 300, w: 44, h: 30, shape: 'rect' },
  '4C-07': { x: 772, y: 342, w: 44, h: 30, shape: 'rect' },
  '4C-08': { x: 828, y: 342, w: 44, h: 30, shape: 'rect' },
  'day-room': { x: 764, y: 388, w: 200, h: 44, shape: 'rect' },

  // --- 4D West Observation — 4-bed ward (Room 461) + Staff Bases ---
  'room-4d-a': { x: 36, y: 196, w: 200, h: 88, shape: 'rect' },
  '4D-01': { x: 44, y: 204, w: 44, h: 30, shape: 'rect' },
  '4D-02': { x: 100, y: 204, w: 44, h: 30, shape: 'rect' },
  '4D-03': { x: 44, y: 246, w: 44, h: 30, shape: 'rect' },
  '4D-04': { x: 100, y: 246, w: 44, h: 30, shape: 'rect' },
  'staff-base-a': { x: 36, y: 292, w: 96, h: 44, shape: 'rect' },
  'staff-base-b': { x: 140, y: 292, w: 96, h: 44, shape: 'rect' },
  'clean-supply': { x: 36, y: 344, w: 96, h: 44, shape: 'rect' },
  'equipment-room': { x: 140, y: 344, w: 96, h: 44, shape: 'rect' },

  // --- 4D quiet rooms — inner courtyard single bays (Rooms 462–464) ---
  '4D-05': { x: 268, y: 188, w: 60, h: 40, shape: 'bay-inner-n' },
  '4D-06': { x: 336, y: 188, w: 60, h: 40, shape: 'bay-inner-n' },
  '4D-07': { x: 268, y: 392, w: 60, h: 40, shape: 'bay-inner-s' },

  // --- Central Courtyard with subtle trees ---
  courtyard: { x: 252, y: 240, w: 496, h: 140, shape: 'rect' },
  'tree-1': { x: 300, y: 276, w: 12, h: 12, shape: 'rect' },
  'tree-2': { x: 380, y: 320, w: 12, h: 12, shape: 'rect' },
  'tree-3': { x: 470, y: 272, w: 12, h: 12, shape: 'rect' },
  'tree-4': { x: 560, y: 318, w: 12, h: 12, shape: 'rect' },
  'tree-5': { x: 650, y: 276, w: 12, h: 12, shape: 'rect' },
  'tree-6': { x: 712, y: 330, w: 12, h: 12, shape: 'rect' },
};

export { BED_LAYOUT };
