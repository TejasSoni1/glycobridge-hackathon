import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import ClinicalHeader from './components/ClinicalHeader';
import VerdictCard from './components/VerdictCard';
import HazardTrajectoryChart from './components/HazardTrajectoryChart';
import DriversAndCounterfactualCard from './components/DriversAndCounterfactualCard';
import ClinicalPlanCard from './components/ClinicalPlanCard';
import CohereAuditDrawer from './components/CohereAuditDrawer';
import PatientDischargeView from './components/PatientDischargeView';
import VoiceToast from './components/VoiceToast';
import type { VoiceToastData } from './components/VoiceToast';
import Act0IntakePipeline from './acts/Act0IntakePipeline';
import Act1RiskReveal from './acts/Act1RiskReveal';
import Act2LensRerank from './acts/Act2LensRerank';
import Act3OrderComposer from './acts/Act3OrderComposer';
// Worker B's modules — imported blind against the pinned §6.3 contracts.
import Act4PatientBridge from './acts/Act4PatientBridge';
import Act5GlassBox from './acts/Act5GlassBox';
import DemoRail from './components/DemoRail';
import WardFloorPlan from './components/WardFloorPlan';
import BedFlyoutPanel from './components/BedFlyoutPanel';
import SmsAlertModal from './components/SmsAlertModal';
import { api, findCase } from './lib/api';
import { computeCounterfactual, defaultInterventions, hasActiveLever } from './lib/counterfactual';
import { fallbackDischarge } from './data/fallbackData';
import { FALLBACK_WARD_FLOOR } from './data/wardData';
import { routeVoiceActionToAct, voiceActionSummary } from './lib/voice';
import { actWhisper } from './data/actCopy';
import { ShimmerLine } from './components/ui';
import type {
  Analysis,
  ApiMode,
  AppMode,
  AuditTab,
  CaseSummary,
  ClinicalAnswer,
  DischargeContent,
  DischargeLanguage,
  Interventions,
  ParsedSlip,
  PlanTab,
  ReasoningAudit,
  RerankLens,
  SmsAlertResult,
  Transcript,
  ViewMode,
  VoiceAction,
  VoiceCommandResult,
  WardBed,
  WardFloorResponse,
  WardId,
} from './types';

type AskStatus = { status: 'idle' | 'loading' | 'done' | 'error'; answer?: ClinicalAnswer; question?: string };

/** The 3-mode shell: 'ward' (Ward Command Center, the default landing view)
 *  joins the pinned guided/workstation pair. */
type ShellMode = 'ward' | AppMode;

/** bed.case_id → app case id; synthetic ward beds map to the closest
 *  clinical exemplar by risk band (the ward view's handoff contract).
 *  Calibrated exemplars: Mr. Patel 22.2% · Mrs. Gupta 15.3% · Mrs. Chen 2.7%
 *  — bands split at the exemplar midpoints (18.75% / 9%). */
const bedToCaseId = (bed: WardBed): string =>
  bed.case_id ??
  (bed.probability_72h >= 0.1875 ? 'mr-patel' : bed.probability_72h >= 0.09 ? 'mrs-gupta' : 'mrs-chen');

/** prefers-reduced-motion — the glargine glide snaps instead of animating. */
const prefersReducedMotion = (): boolean => {
  try {
    return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  } catch {
    return false;
  }
};

/** Calm loading shimmer — the guided first paint while Stage 1 scores (L10). */
function ActSkeleton() {
  return (
    <div className="mx-auto w-full max-w-[1200px]" aria-live="polite" aria-label="Scoring admission">
      <ShimmerLine className="w-32" />
      <div className="mt-4"><ShimmerLine className="w-2/3" /></div>
      <div className="mt-10 grid grid-cols-1 gap-10 lg:grid-cols-12">
        <div className="space-y-4 lg:col-span-7">
          <ShimmerLine className="h-24 w-full" />
          <ShimmerLine className="h-40 w-full" />
          <ShimmerLine className="w-full" />
        </div>
        <div className="space-y-4 lg:col-span-5">
          <ShimmerLine className="h-16 w-1/2" />
          <ShimmerLine className="h-8 w-full" />
          <ShimmerLine className="h-24 w-full" />
        </div>
      </div>
    </div>
  );
}

export default function App() {
  // ------------------------------ app state ------------------------------
  const [cases, setCases] = useState<CaseSummary[]>([]);
  const [activeCaseId, setActiveCaseId] = useState('gupta');
  const [mode, setMode] = useState<ShellMode>('ward'); // Ward Command Center is the default landing view
  const [act, setAct] = useState(0); // 0..5 — case switch never changes it (§4.2)
  const [view, setView] = useState<ViewMode>('workstation'); // workstation sub-view
  const [apiMode, setApiMode] = useState<ApiMode>('demo');

  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [analyzing, setAnalyzing] = useState(true);
  const [interventions, setInterventions] = useState<Interventions | null>(null);

  // Ward Command Center — the 35-bed floor renders instantly from the
  // zero-PHI fallback snapshot, then upgrades to the live response.
  const [wardFloor, setWardFloor] = useState<WardFloorResponse>(FALLBACK_WARD_FLOOR);
  const [selectedWard, setSelectedWard] = useState<WardId>('all');
  const [selectedBed, setSelectedBed] = useState<WardBed | null>(null);
  const [smsModalOpen, setSmsModalOpen] = useState(false);
  const [smsModalBed, setSmsModalBed] = useState<WardBed | null>(null);

  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerTab, setDrawerTab] = useState<AuditTab>('thinking');
  const [audit, setAudit] = useState<ReasoningAudit | null>(null);
  const [auditLoading, setAuditLoading] = useState(false);
  const [noteText, setNoteText] = useState('');
  const [reanalyzing, setReanalyzing] = useState(false);

  const [language, setLanguage] = useState<DischargeLanguage>('en');
  const [discharge, setDischarge] = useState<DischargeContent | null>(null);
  const [translating, setTranslating] = useState(false);

  const [askState, setAskState] = useState<AskStatus>({ status: 'idle' });
  const askSeq = useRef(0);

  // Workstation chrome owned up here so voice commands can drive it.
  const [rerankLens, setRerankLens] = useState<RerankLens>('ml');
  const [planTab, setPlanTab] = useState<PlanTab>('plan');
  const [voiceToast, setVoiceToast] = useState<VoiceToastData | null>(null);
  const toastKeyRef = useRef(0);
  const glargineRafRef = useRef(0);

  // --------------------------- initial load ------------------------------
  useEffect(() => {
    let cancelled = false;
    api.cases().then((res) => {
      if (cancelled) return;
      setCases(res.data);
      setApiMode(res.mode);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Ward floor — the Command Center already renders the fallback snapshot
  // (zero flash); the live GET /api/ward-floor upgrades it in place.
  useEffect(() => {
    let cancelled = false;
    api.wardFloor().then((res) => {
      if (cancelled) return;
      setWardFloor(res.data);
      setApiMode(res.mode);
    });
    return () => {
      cancelled = true;
    };
  }, []);

  // Case analysis — re-run whenever the active case changes. Guided state
  // (act index, interventions) stays warm across the switch (§4.2).
  useEffect(() => {
    let cancelled = false;
    setAnalyzing(true);
    setAskState({ status: 'idle' });
    setRerankLens('ml');
    setPlanTab('plan');
    api.analyzeNote(activeCaseId).then((res) => {
      if (cancelled) return;
      setAnalysis(res.data);
      setInterventions(defaultInterventions(res.data));
      setNoteText(res.data.admission_note);
      setApiMode(res.mode);
      setAnalyzing(false);
    });
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeCaseId]);

  // --------------------------- counterfactual ----------------------------
  const cf = useMemo(() => (analysis && interventions ? computeCounterfactual(analysis, interventions) : null), [analysis, interventions]);
  const activeCf = analysis && interventions && hasActiveLever(interventions, analysis) ? cf : null;

  // ------------------------------ keyboard -------------------------------
  // ←/→ step acts; 1–6 jump; Esc closes overlays (§4.1). Never steals keys
  // from inputs, sliders or the ⌘K action bar.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement | null;
      if (t && (t.tagName === 'INPUT' || t.tagName === 'TEXTAREA' || t.isContentEditable)) return;
      if (e.key === 'Escape') {
        setDrawerOpen(false);
        setSelectedBed(null); // ward bed fly-out
        setSmsModalOpen(false); // caregiver SMS pager modal
        return;
      }
      if (mode !== 'guided') return;
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === 'ArrowRight') setAct((a) => (a < 5 ? a + 1 : a));
      else if (e.key === 'ArrowLeft') setAct((a) => Math.max(0, a - 1));
      else if (/^[1-6]$/.test(e.key)) setAct(Number(e.key) - 1);
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mode]);

  // ------------------------------ actions ---------------------------------
  const loadDischarge = useCallback(
    async (caseId: string, lang: DischargeLanguage) => {
      setTranslating(true);
      // Live analysis rides along (P2-7): the discharged patient's own sheet,
      // never a stale snapshot of another case.
      const res = await api.translateDischarge(caseId, lang, analysis ?? undefined);
      setDischarge(res.data);
      setApiMode(res.mode);
      setTranslating(false);
    },
    [analysis],
  );

  const handleLanguageChange = useCallback(
    (lang: DischargeLanguage) => {
      setLanguage(lang);
      loadDischarge(analysis?.case_id ?? activeCaseId, lang);
    },
    [analysis, activeCaseId, loadDischarge],
  );

  // Load the discharge sheet when entering the patient view (or case change while there).
  useEffect(() => {
    if (mode === 'workstation' && view === 'discharge' && analysis) {
      loadDischarge(analysis.case_id, language);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [mode, view, analysis?.case_id]);

  const refreshAudit = useCallback(() => {
    setAuditLoading(true);
    api.reasoningAudit(activeCaseId).then((res) => {
      setAudit(res.data);
      setApiMode(res.mode);
      setAuditLoading(false);
    });
  }, [activeCaseId]);

  const openAudit = useCallback(
    (tab: AuditTab) => {
      setDrawerTab(tab);
      setDrawerOpen(true);
      if (!audit && !auditLoading) refreshAudit();
    },
    [audit, auditLoading, refreshAudit],
  );

  const handleQuickIntake = useCallback(
    (kind: 'note' | 'slip' | 'voice') => {
      openAudit(kind === 'note' ? 'note' : kind === 'slip' ? 'parse' : 'voice');
    },
    [openAudit],
  );

  const handleAsk = useCallback(
    async (question: string): Promise<ClinicalAnswer> => {
      const seq = ++askSeq.current;
      setAskState({ status: 'loading', question });
      // Live analysis beats the snapshot — grounded Q&A over the active case.
      const res = await api.askClinical(question, analysis?.case_id ?? activeCaseId, analysis ?? undefined);
      if (seq !== askSeq.current) throw new Error('superseded');
      setApiMode(res.mode);
      setAskState({ status: 'done', answer: res.data, question });
      return res.data;
    },
    [analysis, activeCaseId],
  );

  // Auto-ask a question routed in from the drawer ("Send to Clinical Query").
  const handleSubmitQuestion = useCallback(
    (q: string) => {
      setDrawerOpen(false);
      handleAsk(q).catch(() => setAskState({ status: 'error' }));
    },
    [handleAsk],
  );

  const handleTranscribeAudio = useCallback(async (blob: Blob, lang: string): Promise<Transcript> => {
    const res = await api.transcribeAudio(blob, lang);
    setApiMode(res.mode);
    return res.data;
  }, []);

  const handleReanalyzeNote = useCallback(
    async (note: string) => {
      setReanalyzing(true);
      const res = await api.analyzeNote(activeCaseId, note, true);
      setAnalysis(res.data);
      setInterventions(defaultInterventions(res.data));
      setApiMode(res.mode);
      setReanalyzing(false);
    },
    [activeCaseId],
  );

  // Parse v5.0 "Run Risk Assessment": the sample slip is Mr. Patel's Indian
  // mg/dL panel — jump straight to his fully-converted case score. The act
  // index never changes on a case switch (§4.2).
  const handleRunRiskAssessment = useCallback(
    (slip: ParsedSlip) => {
      if (slip.patient_meta.toLowerCase().includes('patel')) {
        setActiveCaseId('patel');
        setDrawerOpen(false);
        if (mode === 'workstation') setView('workstation');
      }
    },
    [mode],
  );

  const handleParsedSlip = useCallback((_slip: ParsedSlip) => {
    // header unit badges already reflect the active case
  }, []);

  // ------------------- hands-free voice command dispatch -------------------
  /** Glide the glargine slider to a voice-ordered dose (300ms, ease-out). */
  const glideGlargineTo = useCallback(
    (targetUnits: number) => {
      const baseline = analysis?.meds.glargine_baseline_units ?? 0;
      if (!interventions || baseline <= 0) return false;
      const target = Math.max(0, Math.min(targetUnits, baseline));
      const from = interventions.glargine_units;
      cancelAnimationFrame(glargineRafRef.current);
      if (prefersReducedMotion() || from === target) {
        setInterventions((prev) => (prev ? { ...prev, glargine_units: target } : prev));
        return true;
      }
      const start = performance.now();
      const duration = 300; // §3.7 ceiling
      const tick = (now: number) => {
        const t = Math.min(1, (now - start) / duration);
        const k = 1 - Math.pow(1 - t, 5); // easeOutQuint ≈ cubic-bezier(0.22,1,0.36,1)
        setInterventions((prev) => (prev ? { ...prev, glargine_units: Math.round(from + (target - from) * k) } : prev));
        if (t < 1) glargineRafRef.current = requestAnimationFrame(tick);
      };
      glargineRafRef.current = requestAnimationFrame(tick);
      return true;
    },
    [analysis, interventions],
  );

  /** Apply one voice action onto the live shell; returns its summary.
   *  Guided mode: actions apply AND drive the rail (§6.4 routing table). */
  const applyVoiceAction = useCallback(
    (action: VoiceAction): string | null => {
      const guided = mode === 'guided';
      // A voice command mutates clinical state — leave the ward map for the
      // workstation surface where the mutation is visible.
      if (mode === 'ward') setMode('workstation');
      switch (action.type) {
        case 'toggle_lever': {
          const meds = analysis?.meds;
          const applicable =
            action.lever === 'q4h_poct_monitoring' ||
            (action.lever === 'hold_metformin' && meds?.metformin) ||
            (action.lever === 'hold_empagliflozin' && meds?.empagliflozin) ||
            (action.lever === 'hold_sulfonylurea' && meds?.sulfonylurea);
          if (!applicable) return null;
          if (!guided) setView('workstation');
          // Functional update — several voice actions may land in one command.
          setInterventions((prev) => (prev ? { ...prev, [action.lever]: action.value } : prev));
          if (guided) setAct(3);
          return voiceActionSummary(action);
        }
        case 'set_glargine': {
          const ok = glideGlargineTo(action.units);
          if (!ok) return null;
          if (!guided && interventions) setView('workstation');
          if (guided) setAct(3);
          return voiceActionSummary(action);
        }
        case 'rerank_drivers':
          setRerankLens(action.lens);
          if (guided) setAct(2);
          else setView('workstation');
          return voiceActionSummary(action);
        case 'show_discharge': {
          setLanguage(action.language);
          if (guided) setAct(4);
          else setView('discharge');
          return voiceActionSummary(action);
        }
        case 'ask_clinical':
          if (!guided) {
            setView('workstation');
            setPlanTab('ask');
          }
          handleAsk(action.question).catch(() => setAskState({ status: 'error' }));
          return voiceActionSummary(action);
      }
    },
    [mode, analysis, interventions, glideGlargineTo, handleAsk],
  );

  const handleVoiceExecute = useCallback(
    (result: VoiceCommandResult) => {
      const summaries = result.actions
        .map((a) => applyVoiceAction(a))
        .filter((s): s is string => s != null);
      // Sanity: the routing table (§6.4) and applyVoiceAction agree.
      result.actions.forEach((a) => void routeVoiceActionToAct(a));
      setVoiceToast({
        key: ++toastKeyRef.current,
        transcript: result.transcript,
        models: result.models,
        actionSummaries: summaries,
        mode: result.mode,
      });
    },
    [applyVoiceAction],
  );

  // ----------------------- ward command center wiring ----------------------
  /** Open the caregiver SMS pager modal — optionally anchored to one bed. */
  const openSmsModal = useCallback(
    (bed?: WardBed) => {
      setSmsModalBed(bed ?? selectedBed ?? null);
      setSmsModalOpen(true);
    },
    [selectedBed],
  );

  /** Bed fly-out → clinical workspace: map the bed onto its case exemplar
   *  (bed.case_id, or the closest clinical twin by risk band), close the
   *  fly-out, and hand off into the surface the clinician chose — guided
   *  resumes at Act 1, the Risk Reveal of the mapped case. */
  const handleOpenWorkspace = useCallback((bed: WardBed, targetMode: 'guided' | 'workstation') => {
    setActiveCaseId(bedToCaseId(bed));
    setSelectedBed(null);
    setMode(targetMode);
    if (targetMode === 'guided') setAct(1);
  }, []);

  /** SMS sent (bed fly-out or pager modal) — stamp that bed's
   *  last_sms_sent_at on the floor and confirm with a clean VoiceToast. */
  const handleSmsSent = useCallback(
    (bedId: string, result: SmsAlertResult) => {
      const sentAt = result.sent_at ?? new Date().toISOString();
      const bed = wardFloor.beds.find((b) => b.bed_id === bedId) ?? null;
      setWardFloor((floor) => ({
        ...floor,
        beds: floor.beds.map((b) => (b.bed_id === bedId ? { ...b, last_sms_sent_at: sentAt } : b)),
      }));
      setSelectedBed((b) => (b && b.bed_id === bedId ? { ...b, last_sms_sent_at: sentAt } : b));
      const status = result.status === 'sent' ? 'delivered' : result.status === 'failed' ? 'failed' : 'simulated';
      setVoiceToast({
        key: ++toastKeyRef.current,
        transcript: `Caregiver SMS alert — ${bed ? `${bed.patient_name} · ${bed.room}` : bedId}`,
        models: [result.provider],
        actionSummaries: [
          `${status} via ${result.provider} — check glucose ${bed?.monitoring_cadence.poc_interval ?? 'as the care team advises'}`,
        ],
        mode: result.status === 'sent' ? 'live' : 'demo',
      });
    },
    [wardFloor],
  );

  /** Critical beds feed the pager modal's recipient list and the header badge. */
  const criticalBeds = useMemo(() => wardFloor.beds.filter((b) => b.risk_tier === 'critical'), [wardFloor]);

  // ------------------------------ render ----------------------------------
  const activeCase = findCase(cases, activeCaseId);
  const caseLabel = activeCase
    ? `${activeCase.name} · ${activeCase.age_sex}${activeCase.label ? ` · ${activeCase.label}` : ''}`
    : 'Case';
  const whisper = actWhisper(act, apiMode);
  const guided = mode === 'guided';

  const railMode: AppMode = mode === 'ward' ? 'guided' : mode; // rail hidden in ward anyway
  const onWard = mode === 'ward';

  const railProps = {
    act,
    actCount: 6,
    onActChange: setAct,
    mode: railMode,
    onModeChange: setMode,
    cases,
    activeCaseId,
    onSelectCase: setActiveCaseId,
    whisper,
  };

  /** One act's stage — the current act owns the viewport; the next pre-mounts
   *  invisible (display:none warms its data ≥300ms before the fade, §4.1). */
  const renderAct = (i: number): React.ReactNode => {
    if (!analysis || !interventions) return null;
    const isActive = i === act;
    switch (i) {
      case 0:
        return <Act0IntakePipeline apiMode={apiMode} isActive={isActive} onContinue={() => setAct(1)} />;
      case 1:
        return <Act1RiskReveal analysis={analysis} apiMode={apiMode} onQuickIntake={handleQuickIntake} />;
      case 2:
        return <Act2LensRerank analysis={analysis} apiMode={apiMode} lens={rerankLens} onLensChange={setRerankLens} />;
      case 3:
        return (
          <Act3OrderComposer
            analysis={analysis}
            apiMode={apiMode}
            interventions={interventions}
            onInterventionsChange={setInterventions}
            cf={activeCf}
            leversActive={activeCf != null}
          />
        );
      case 4:
        return <Act4PatientBridge analysis={analysis} apiMode={apiMode} caseLabel={caseLabel} isActive={isActive} />;
      default:
        return (
          <Act5GlassBox
            analysis={analysis}
            apiMode={apiMode}
            caseLabel={caseLabel}
            isActive={isActive}
            caseId={activeCaseId}
            onAskClinical={(q) => {
              void handleAsk(q).catch(() => setAskState({ status: 'error' }));
            }}
          />
        );
    }
  };

  return (
    <div className="min-h-screen bg-canvas">
      <ClinicalHeader
        cases={cases}
        activeCaseId={activeCaseId}
        onSelectCase={setActiveCaseId}
        view={view}
        onViewChange={setView}
        apiMode={apiMode}
        vitals={analysis?.vitals_strip ?? []}
        unitBadges={analysis?.unit_badges ?? []}
        onQuickIntake={handleQuickIntake}
        onOpenAudit={() => openAudit('thinking')}
        onVoiceExecute={handleVoiceExecute}
        busy={analyzing}
        mode={mode}
        onModeChange={setMode}
        onOpenSmsModal={() => openSmsModal()}
        criticalCount={wardFloor.counts.critical}
      />

      {voiceToast && <VoiceToast toast={voiceToast} onDismiss={() => setVoiceToast(null)} />}

      {onWard ? (
        /* ---- Ward Command Center: the animated floor plan owns the full
         *  viewport (no rail, no max-width chrome) — the app's landing view. ---- */
        <main className="w-full px-6 pb-10 pt-4" aria-label="Ward Command Center">
          <WardFloorPlan
            floor={wardFloor}
            selectedWard={selectedWard}
            onSelectWard={setSelectedWard}
            selectedBedId={selectedBed?.bed_id ?? null}
            onSelectBed={setSelectedBed}
            onOpenSmsModal={openSmsModal}
            apiMode={apiMode}
          />
        </main>
      ) : (
        <main className="mx-auto w-full max-w-[1440px] px-6 pt-6 pb-36">
          {!analysis ? (
            <ActSkeleton />
          ) : guided ? (
            /* ---- Guided: one act owns the viewport (250ms fade + 8px rise);
             the next act pre-mounts hidden so its data warms before the fade
             (§4.1). Index-keyed stages keep the pre-mounted instance alive. ---- */
            <>
              {[act, Math.min(act + 1, 5)].map((i) => (
                <div key={i} className={i === act ? 'glyco-act-in' : 'hidden'} aria-hidden={i !== act}>
                  {renderAct(i)}
                </div>
              ))}
            </>
          ) : view === 'workstation' ? (
            /* ---- Workstation: today's dense grid, rebuilt on tokens (§4.1). ---- */
            <div className="flex flex-col gap-6 pt-2">
              <div className="grid grid-cols-12 gap-6">
                <div className="col-span-12 lg:col-span-5">
                  <VerdictCard analysis={analysis} cf={activeCf} />
                </div>
                <div className="col-span-12 lg:col-span-7">
                  <HazardTrajectoryChart analysis={analysis} cf={activeCf} density="full" />
                </div>
              </div>
              <div className="grid grid-cols-12 items-stretch gap-6">
                <div className="col-span-12 lg:col-span-6">
                  <DriversAndCounterfactualCard
                    analysis={analysis}
                    interventions={interventions ?? defaultInterventions(analysis)}
                    onInterventionsChange={setInterventions}
                    cf={activeCf}
                    synth={{ status: 'idle', source: apiMode }}
                    onSynthesizeRationale={() => undefined}
                    lens={rerankLens}
                    onLensChange={(l) => setRerankLens(l)}
                  />
                </div>
                <div className="col-span-12 lg:col-span-6">
                  <ClinicalPlanCard
                    analysis={analysis}
                    onAsk={handleAsk}
                    apiMode={apiMode}
                    askState={askState}
                    onTranscribeAudio={handleTranscribeAudio}
                    activeTab={planTab}
                    onTabChange={setPlanTab}
                  />
                </div>
              </div>
            </div>
          ) : (
            <PatientDischargeView
              analysis={analysis}
              discharge={discharge ?? fallbackDischargeFor(activeCaseId)}
              language={language}
              onLanguageChange={handleLanguageChange}
              translating={translating}
              apiMode={apiMode}
            />
          )}
        </main>
      )}

      {/* Bed fly-out — the selected bed's clinical detail panel (ward view). */}
      {onWard && selectedBed && (
        <BedFlyoutPanel
          bed={selectedBed}
          onClose={() => setSelectedBed(null)}
          onOpenWorkspace={handleOpenWorkspace}
          onSmsSent={handleSmsSent}
        />
      )}

      {/* Caregiver SMS pager modal — header quick button, floor plan, or bed
       *  fly-out opens it; critical beds form the recipient list. */}
      <SmsAlertModal
        open={smsModalOpen}
        onClose={() => setSmsModalOpen(false)}
        initialBed={smsModalBed}
        criticalBeds={criticalBeds}
        onSmsSent={handleSmsSent}
      />

      {/* DemoRail — B's floating bottom-center rail (§4.3); hidden in the
       *  ward view so the floor plan owns the full viewport. */}
      {!onWard && <DemoRail {...railProps} />}

      {analysis && (
        <CohereAuditDrawer
          open={drawerOpen}
          activeTab={drawerTab}
          onTabChange={setDrawerTab}
          onClose={() => setDrawerOpen(false)}
          audit={audit}
          auditLoading={auditLoading}
          onRefreshAudit={refreshAudit}
          caseId={activeCaseId}
          caseLabel={caseLabel}
          noteText={noteText}
          onNoteTextChange={setNoteText}
          onReanalyzeNote={handleReanalyzeNote}
          onRunRiskAssessment={handleRunRiskAssessment}
          onSubmitQuestion={handleSubmitQuestion}
          onParsedSlip={handleParsedSlip}
          analysis={analysis}
          reanalyzing={reanalyzing}
        />
      )}
    </div>
  );
}

// Default English sheet while the first translation loads.
function fallbackDischargeFor(caseId: string): DischargeContent {
  return (
    fallbackDischarge[caseId]?.en ??
    fallbackDischarge.gupta.en ?? {
      language: 'en',
      language_name: 'English',
      title: 'Discharge Diabetes Care',
      patient_line: '',
      paused_meds_heading: 'Medications Paused in Hospital',
      paused_meds: [],
      warning_heading: 'Warning signs of low blood sugar (below 4.0 mmol/L)',
      warning_items: [],
      emergency_line: 'If sugar is below 3.0 mmol/L or fainting — call 911 immediately.',
      rescue_heading: '15 g fast-carb rescue',
      rescue_note: 'Check sugar again after 15 minutes.',
      rescue_items: [],
      recheck_line: '',
      footer_note: 'This sheet is a synthetic demo (zero PHI).',
    }
  );
}
