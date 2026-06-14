import { useEffect, useMemo, useRef, useState } from 'react';
/* eslint-disable react-refresh/only-export-components */
import {
  Brain,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Circle,
  ExternalLink,
  ListChecks,
  LoaderCircle,
  MessageCircleQuestion,
  Search,
  Sparkles,
} from 'lucide-react';

const truncate = (text, max = 160) => {
  const value = String(text || '').trim();
  if (value.length <= max) return value;
  return `${value.slice(0, max - 1)}…`;
};

const toolIcon = (tool, size = 12) => {
  if (tool === 'search') return <Search size={size} aria-hidden="true" />;
  if (tool === 'ask_user') return <MessageCircleQuestion size={size} aria-hidden="true" />;
  if (tool === 'plan') return <ListChecks size={size} aria-hidden="true" />;
  return <Sparkles size={size} aria-hidden="true" />;
};

/** Group plans + calls into per-step phases (one row per loop step). */
export function buildAgentPhases(
  plans,
  calls,
  { currentStep = 0, includePendingStep = false } = {},
) {
  const safePlans = Array.isArray(plans) ? plans : [];
  const safeCalls = Array.isArray(calls) ? calls : [];
  const stepSet = new Set();

  safePlans.forEach((plan) => {
    if (plan?.step != null) stepSet.add(plan.step);
  });
  safeCalls.forEach((call) => {
    if (call?.step != null) stepSet.add(call.step);
  });
  if (includePendingStep && currentStep > 0) {
    stepSet.add(currentStep);
  }

  const steps = [...stepSet].sort((a, b) => a - b);

  if (!steps.length) {
    if (!safePlans.length && !safeCalls.length) return [];
    const thought = safePlans[safePlans.length - 1]?.text || '';
    return [{ step: 1, thought, calls: safeCalls }];
  }

  return steps.map((step) => {
    const planForStep = [...safePlans].reverse().find((plan) => plan.step === step);
    return {
      step,
      thought: planForStep?.text || '',
      calls: safeCalls.filter((call) => call.step === step),
    };
  });
}

/** Roll up every search result the agent produced, deduped by URL/title+target. */
function collectSources(calls) {
  const seen = new Map();
  for (const call of calls || []) {
    if (call.tool !== 'search') continue;
    const batches = call.output?.batches;
    if (!Array.isArray(batches)) continue;
    for (const batch of batches) {
      if (!batch) continue;
      const target = batch.target || 'source';
      for (const result of batch.results || []) {
        if (!result) continue;
        const key = (result.url || `${target}::${result.title}`).trim();
        if (!key) continue;
        if (seen.has(key)) continue;
        seen.set(key, {
          key,
          target,
          title: result.title || result.url || 'Untitled source',
          url: result.url || '',
          court: result.court || '',
          date: result.date || '',
          excerpt: result.excerpt || '',
        });
      }
    }
  }
  return [...seen.values()];
}

function phaseSummaryParts(phase) {
  const parts = [];
  if (phase.thought) parts.push(truncate(phase.thought, 110));
  if (phase.calls.length) {
    const tools = [...new Set(phase.calls.map((call) => call.tool))];
    const searchTotal = phase.calls
      .filter((call) => call.tool === 'search')
      .reduce((sum, call) => sum + (call.args?.queries?.length || 0), 0);
    if (searchTotal) parts.push(`${searchTotal} ${searchTotal === 1 ? 'query' : 'queries'}`);
    else parts.push(tools.join(', '));
  }
  return parts;
}

function PhaseRow({ phase, isLatest, isActive, hasWorkflow }) {
  // The currently-running phase is always expanded so the user can see live
  // reasoning. Past phases collapse by default and are individually toggleable.
  const isLive = isLatest && isActive;
  const [userOpen, setUserOpen] = useState(false);
  const open = isLive || userOpen;

  const hasTools = phase.calls.length > 0;
  const thoughtPending = isLive && !phase.thought && !hasTools;
  const summaryParts = phaseSummaryParts(phase);
  const stepLabel = hasWorkflow ? `Step ${phase.step}` : `${phase.step}`;

  const dotState = isLive ? 'active' : 'done';

  return (
    <li className={`agent-phase ${dotState} ${open ? 'open' : ''}`}>
      <div className="agent-phase-rail">
        <span className={`agent-phase-dot ${dotState}`}>
          {isLatest && isActive ? (
            <LoaderCircle size={10} className="spin" aria-hidden="true" />
          ) : (
            <Check size={9} aria-hidden="true" strokeWidth={3} />
          )}
        </span>
      </div>

      <div className="agent-phase-content">
        <button
          type="button"
          className="agent-phase-summary"
          onClick={() => {
            if (isLive) return;
            setUserOpen((value) => !value);
          }}
          aria-expanded={open}
        >
          <span className="agent-phase-step-tag">{stepLabel}</span>
          <span className="agent-phase-summary-text">
            {summaryParts.length
              ? summaryParts.map((part, idx) => (
                  <span key={idx} className="agent-phase-summary-fragment">{part}</span>
                ))
              : <span className="agent-phase-summary-fragment muted">Planning…</span>}
          </span>
          <ChevronDown size={13} className="agent-phase-toggle" aria-hidden="true" />
        </button>

        {open && (
          <div className="agent-phase-body">
            <section className="agent-thought">
              <div className="agent-phase-label">
                <Brain size={11} aria-hidden="true" />
                <span>Reasoning</span>
              </div>
              {phase.thought ? (
                <p>{phase.thought}</p>
              ) : (
                <p className="agent-thought-placeholder">
                  {thoughtPending ? 'Planning next move…' : 'No reasoning recorded.'}
                </p>
              )}
            </section>

            {(hasTools || (isLatest && isActive)) && (
              <section className="agent-tools">
                <div className="agent-phase-label">
                  <span>Actions</span>
                  {hasTools && (
                    <span className="agent-tools-count">{phase.calls.length}</span>
                  )}
                </div>
                {hasTools ? (
                  <ol className="agent-activity-calls">
                    {phase.calls.map((call) => (
                      <ToolCallRow key={call.id} call={call} />
                    ))}
                  </ol>
                ) : (
                  <p className="agent-tools-placeholder">Waiting for tool calls…</p>
                )}
              </section>
            )}
          </div>
        )}
      </div>
    </li>
  );
}

function ToolCallRow({ call }) {
  const isSearch = call.tool === 'search';
  const queries = isSearch ? call.args?.queries || [] : [];
  const batches = call.output?.batches?.filter(Boolean) || [];
  const totalResults = batches.reduce(
    (sum, b) => sum + (b.result_count ?? b.results?.length ?? 0),
    0,
  );
  const progress = call.output?.total
    ? `${call.output.completed || 0}/${call.output.total}`
    : null;

  return (
    <li className={`agent-call ${call.status || ''}`}>
      <div className="agent-call-head">
        <span className="agent-call-icon">{toolIcon(call.tool, 11)}</span>
        <code className="agent-call-tool">{call.tool}</code>
        {isSearch && progress && (
          <span className="agent-call-meta">{progress} queries</span>
        )}
        {isSearch && !progress && queries.length > 0 && (
          <span className="agent-call-meta">{queries.length} queries</span>
        )}
        {call.status === 'done' && (
          <span className="agent-call-status-done">
            <CheckCircle2 size={11} aria-hidden="true" />
            {isSearch && totalResults > 0 ? `${totalResults} results` : 'done'}
          </span>
        )}
        {call.status === 'running' && (
          <span className="agent-call-status-running">
            <LoaderCircle size={11} className="spin" aria-hidden="true" />
            running
          </span>
        )}
      </div>

      {isSearch && queries.length > 0 && (
        <ul className="agent-tool-queries">
          {queries.map((query, idx) => {
            const target = query.target || query.search_target || 'source';
            const text = query.query || query.search_statement || '';
            const batch = batches.find((b) => b && b.query === text && b.target === target)
              || batches[idx]
              || null;
            const status = batch
              ? batch.error
                ? 'error'
                : 'done'
              : call.status === 'done'
                ? 'done'
                : 'running';
            return (
              <li key={`q-${idx}`} className={`agent-tool-query ${status}`}>
                <span className="agent-tool-query-target">{target}</span>
                <span className="agent-tool-query-text" title={text}>{truncate(text, 180)}</span>
                <span className="agent-tool-query-result">
                  {status === 'running' && <LoaderCircle size={10} className="spin" aria-hidden="true" />}
                  {status === 'done' && (
                    <>
                      {batch?.result_count ?? batch?.results?.length ?? 0}
                      <span className="agent-tool-query-result-unit">hits</span>
                    </>
                  )}
                  {status === 'error' && 'error'}
                </span>
              </li>
            );
          })}
        </ul>
      )}

      {call.tool === 'ask_user' && call.args?.question && (
        <p className="agent-tool-question">{call.args.question}</p>
      )}

      {call.output?.error && (
        <p className="agent-tool-error">{call.output.error}</p>
      )}
    </li>
  );
}

function WorkflowCard({ workflow, currentStep, isActive }) {
  const declaredAt = workflow.declaredAt || 1;
  const declaredOnFirstStep = declaredAt <= 1;
  const totalSteps = workflow.steps.length;

  // Map each plan step (1..n) onto a loop step starting from declaredAt+1
  // (since the loop step where plan was emitted is treated as setup).
  const stepStatuses = workflow.steps.map((_, idx) => {
    const correspondingLoopStep = declaredOnFirstStep
      ? declaredAt + idx
      : declaredAt + idx + 1;
    if (currentStep >= correspondingLoopStep + 1) return 'done';
    if (currentStep === correspondingLoopStep && isActive) return 'active';
    if (currentStep > correspondingLoopStep) return 'done';
    return 'pending';
  });

  const completedCount = stepStatuses.filter((s) => s === 'done').length;

  return (
    <section className="agent-workflow">
      <header className="agent-workflow-head">
        <ListChecks size={13} aria-hidden="true" />
        <span className="agent-workflow-title">{workflow.title}</span>
        <span className="agent-workflow-count">
          {completedCount}/{totalSteps}
        </span>
      </header>
      <ol className="agent-workflow-steps">
        {workflow.steps.map((step, idx) => {
          const status = stepStatuses[idx];
          return (
            <li key={idx} className={`agent-workflow-step ${status}`}>
              <span className="agent-workflow-step-bullet" aria-hidden="true">
                {status === 'done' ? (
                  <Check size={11} strokeWidth={3} />
                ) : status === 'active' ? (
                  <LoaderCircle size={11} className="spin" />
                ) : (
                  <Circle size={9} />
                )}
              </span>
              <div className="agent-workflow-step-body">
                <p className="agent-workflow-step-label">{step.label}</p>
                {step.detail && (
                  <p className="agent-workflow-step-detail">{step.detail}</p>
                )}
              </div>
            </li>
          );
        })}
      </ol>
    </section>
  );
}

function SourcesTray({ sources, isActive }) {
  const [open, setOpen] = useState(false);
  if (!sources.length) return null;

  const visible = open ? sources : sources.slice(0, 5);

  return (
    <section className={`agent-sources ${open ? 'open' : ''}`}>
      <header className="agent-sources-head">
        <span className="agent-sources-title">
          {isActive ? 'Sources gathered' : 'Sources'}
        </span>
        <span className="agent-sources-count">{sources.length}</span>
      </header>
      <ul className="agent-sources-list">
        {visible.map((source) => (
          <li key={source.key} className="agent-source">
            <span className="agent-source-target">{source.target}</span>
            <div className="agent-source-body">
              {source.url ? (
                <a
                  className="agent-source-link"
                  href={source.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  <span>{truncate(source.title, 200)}</span>
                  <ExternalLink size={10} aria-hidden="true" />
                </a>
              ) : (
                <span className="agent-source-title">{truncate(source.title, 200)}</span>
              )}
              {(source.court || source.date) && (
                <span className="agent-source-meta">
                  {[source.court, source.date].filter(Boolean).join(' · ')}
                </span>
              )}
              {source.excerpt && (
                <p className="agent-source-excerpt">{truncate(source.excerpt, 220)}</p>
              )}
            </div>
          </li>
        ))}
      </ul>
      {sources.length > 5 && (
        <button
          type="button"
          className="agent-sources-toggle"
          onClick={() => setOpen((value) => !value)}
        >
          {open
            ? 'Show fewer'
            : `Show ${sources.length - 5} more`}
          {open ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
        </button>
      )}
    </section>
  );
}

export default function AgentActivity({
  status,
  plans,
  calls,
  workflow,
  question,
  currentStep = 0,
}) {
  const isActive = status === 'active';

  const phases = useMemo(
    () => buildAgentPhases(plans, calls, { currentStep, includePendingStep: isActive }),
    [plans, calls, currentStep, isActive],
  );

  const sources = useMemo(() => collectSources(calls), [calls]);

  const [historyOpen, setHistoryOpen] = useState(false);

  const phaseRefs = useRef({});
  const latestStep = phases.length ? phases[phases.length - 1].step : null;

  useEffect(() => {
    if (!isActive || latestStep == null) return;
    const node = phaseRefs.current[latestStep];
    node?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' });
  }, [isActive, latestStep, phases.length]);

  const totalSearches = calls?.filter((call) => call.tool === 'search').length || 0;

  if (!phases.length && !workflow && !question && !sources.length) {
    return (
      <div className={`agent-activity ${status || ''}`}>
        <div className="agent-activity-head">
          {isActive ? (
            <LoaderCircle size={13} className="spin" aria-hidden="true" />
          ) : (
            <CheckCircle2 size={13} aria-hidden="true" />
          )}
          <span>{isActive ? 'Working' : status === 'error' ? 'Failed' : 'Done'}</span>
        </div>
      </div>
    );
  }

  // While active: show the live (latest) phase always; older phases live behind
  // a "Show N earlier steps" toggle so the UI stays focused on the current thought.
  // When complete: collapse everything by default so the answer is what stands out.
  const showHistoryButton = isActive && phases.length > 1;
  const livePhase = isActive ? phases[phases.length - 1] : null;
  const historyPhases = isActive ? phases.slice(0, -1) : phases;
  const completedPhases = phases.length;

  return (
    <div className={`agent-activity v2 ${status || ''}`}>
      <header className="agent-activity-head">
        {isActive ? (
          <LoaderCircle size={13} className="spin" aria-hidden="true" />
        ) : status === 'error' ? (
          <CheckCircle2 size={13} aria-hidden="true" />
        ) : (
          <CheckCircle2 size={13} aria-hidden="true" />
        )}
        <span className="agent-activity-status">
          {isActive ? 'Researching' : status === 'error' ? 'Failed' : 'Research complete'}
        </span>
        <span className="agent-activity-meta">
          {completedPhases} {completedPhases === 1 ? 'step' : 'steps'}
          {totalSearches > 0 && ` · ${totalSearches} ${totalSearches === 1 ? 'search' : 'searches'}`}
          {sources.length > 0 && ` · ${sources.length} ${sources.length === 1 ? 'source' : 'sources'}`}
        </span>
      </header>

      {workflow?.steps?.length > 0 && (
        <WorkflowCard workflow={workflow} currentStep={currentStep} isActive={isActive} />
      )}

      <div className="agent-flow">
        {isActive && historyPhases.length > 0 && (
          <>
            {showHistoryButton && (
              <button
                type="button"
                className="agent-flow-toggle"
                onClick={() => setHistoryOpen((value) => !value)}
                aria-expanded={historyOpen}
              >
                {historyOpen ? <ChevronDown size={12} /> : <ChevronRight size={12} />}
                {historyOpen
                  ? `Hide earlier steps`
                  : `Show ${historyPhases.length} earlier ${historyPhases.length === 1 ? 'step' : 'steps'}`}
              </button>
            )}
            {historyOpen && (
              <ul className="agent-phase-list">
                {historyPhases.map((phase) => (
                  <PhaseRow
                    key={phase.step}
                    phase={phase}
                    isLatest={false}
                    isActive={false}
                    hasWorkflow={Boolean(workflow?.steps?.length)}
                  />
                ))}
              </ul>
            )}
          </>
        )}

        {livePhase && (
          <ul className="agent-phase-list live">
            <PhaseRow
              key={livePhase.step}
              phase={livePhase}
              isLatest
              isActive
              hasWorkflow={Boolean(workflow?.steps?.length)}
            />
          </ul>
        )}

        {!isActive && phases.length > 0 && (
          <ul className="agent-phase-list">
            {phases.map((phase, idx) => (
              <PhaseRow
                key={phase.step}
                phase={phase}
                isLatest={idx === phases.length - 1}
                isActive={false}
                hasWorkflow={Boolean(workflow?.steps?.length)}
              />
            ))}
          </ul>
        )}
      </div>

      {sources.length > 0 && <SourcesTray sources={sources} isActive={isActive} />}

      {question && (
        <div className="agent-activity-question">
          <strong>Question</strong>
          <p>{question}</p>
        </div>
      )}
    </div>
  );
}
