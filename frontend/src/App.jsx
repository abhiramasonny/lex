import { useState, useRef, useEffect, useMemo } from 'react';
import './App.css';
import { suggestions } from './data/suggestions';
import { deriveTitle, loadChatState, saveChatState } from './utils/threads';
import {
  createGoogleDoc,
  extractFiles,
  fetchBootstrap,
  planAgentTools,
  streamAgent,
} from './api/lex';
import ChatPanel from './components/chat/ChatPanel';
import Sidebar from './components/layout/Sidebar';
import Topbar from './components/layout/Topbar';
import SettingsModal from './components/settings/SettingsModal';

const initialThreads = [];
const MIN_SIDEBAR_WIDTH = 200;
const MAX_SIDEBAR_WIDTH = 360;
const savedChatState = loadChatState();

const createId = () => {
  if (typeof crypto !== 'undefined' && crypto.randomUUID) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
};

const withoutAttachmentText = (attachment) => ({
  id: attachment.id,
  name: attachment.name,
  mime_type: attachment.mime_type,
  size: attachment.size,
});

const attachmentKey = (attachment) => (
  attachment.id || `${attachment.name || 'attachment'}:${attachment.size || 0}`
);

const mergeAttachmentContexts = (...groups) => {
  const seen = new Set();
  const merged = [];

  groups.flat().forEach((attachment) => {
    if (!attachment?.text) return;
    const key = attachmentKey(attachment);
    if (seen.has(key)) return;
    seen.add(key);
    merged.push(attachment);
  });

  return merged;
};

const collectRecentAttachmentContext = (messages, excludeMessageId, maxAttachments = 4) => {
  const collected = [];

  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (!message || message.id === excludeMessageId) continue;

    const contexts = message.attachmentContext || [];
    if (!contexts.length) continue;

    collected.unshift(...contexts);
    if (collected.length >= maxAttachments) break;
  }

  return mergeAttachmentContexts(collected).slice(-maxAttachments);
};

const buildHistory = (messages, excludeMessageId) => (
  messages
    .filter((message) => (
      message.kind === 'text'
      && (message.role === 'user' || message.role === 'assistant')
      && message.id !== excludeMessageId
    ))
    .map((message) => ({ role: message.role, content: message.content }))
);

export default function App() {
  const [threads, setThreads] = useState(savedChatState?.threads ?? initialThreads);
  const [activeThreadId, setActiveThreadId] = useState(
    savedChatState?.activeThreadId ?? initialThreads[0]?.id ?? null,
  );
  const [input, setInput] = useState(savedChatState?.input ?? '');
  const [sidebarOpen, setSidebarOpen] = useState(savedChatState?.sidebarOpen ?? true);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [sidebarWidth, setSidebarWidth] = useState(savedChatState?.sidebarWidth ?? 240);
  const [availableModels, setAvailableModels] = useState([]);
  const [availableSearchTargets, setAvailableSearchTargets] = useState([]);
  const [activeModelId, setActiveModelId] = useState(savedChatState?.activeModelId ?? null);
  const [temperature, setTemperature] = useState(savedChatState?.temperature ?? 0.0);
  const [maxTokens, setMaxTokens] = useState(savedChatState?.maxTokens ?? null);
  const [busyThreadId, setBusyThreadId] = useState(null);
  const [streamingThreadId, setStreamingThreadId] = useState(null);
  const [bootstrapError, setBootstrapError] = useState('');
  const [attachments, setAttachments] = useState([]);
  const [uploadError, setUploadError] = useState('');
  const [isUploading, setIsUploading] = useState(false);
  const [isResizingSidebar, setIsResizingSidebar] = useState(false);
  const messagesEndRef = useRef(null);
  const textareaRef = useRef(null);
  const fileInputRef = useRef(null);
  const resizeStateRef = useRef({ active: false, startX: 0, startWidth: 240 });
  const threadsRef = useRef(threads);

  useEffect(() => {
    threadsRef.current = threads;
  }, [threads]);

  useEffect(() => {
    saveChatState({
      threads,
      activeThreadId,
      input,
      sidebarOpen,
      sidebarWidth,
      activeModelId,
      temperature,
      maxTokens,
    });
  }, [
    threads,
    activeThreadId,
    input,
    sidebarOpen,
    sidebarWidth,
    activeModelId,
    temperature,
    maxTokens,
  ]);

  const activeThread = threads.find((thread) => thread.id === activeThreadId) || null;
  const messages = useMemo(() => activeThread?.messages ?? [], [activeThread]);
  const isBusy = busyThreadId !== null;
  const isActiveStreaming = activeThreadId !== null && streamingThreadId === activeThreadId;

  useEffect(() => {
    let mounted = true;

    fetchBootstrap()
      .then((data) => {
        if (!mounted) return;
        const models = data?.available_models ?? [];
        const targets = data?.available_search_targets ?? [];
        const defaultModel = data?.default_model || models[0] || null;

        setAvailableModels(models);
        setAvailableSearchTargets(targets);
        setActiveModelId((current) => (
          current && models.includes(current) ? current : defaultModel
        ));
      })
      .catch((error) => {
        if (!mounted) return;
        setBootstrapError(error?.message || 'Unable to load models.');
      });

    return () => { mounted = false; };
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isActiveStreaming]);

  useEffect(() => {
    if (textareaRef.current) {
      textareaRef.current.style.height = 'auto';
      textareaRef.current.style.height = Math.min(textareaRef.current.scrollHeight, 160) + 'px';
    }
  }, [input]);

  useEffect(() => {
    if (!isResizingSidebar) return undefined;

    document.body.style.cursor = 'col-resize';
    document.body.style.userSelect = 'none';

    return () => {
      document.body.style.cursor = '';
      document.body.style.userSelect = '';
    };
  }, [isResizingSidebar]);

  const updateThread = (threadId, updater) => {
    setThreads((prev) => prev.map((thread) => (
      thread.id === threadId ? updater(thread) : thread
    )));
  };

  const appendMessage = (threadId, message) => {
    updateThread(threadId, (thread) => ({
      ...thread,
      messages: [...thread.messages, message],
    }));
  };

  const updateMessage = (threadId, messageId, updater) => {
    updateThread(threadId, (thread) => ({
      ...thread,
      messages: thread.messages.map((message) => {
        if (message.id !== messageId) return message;
        const patch = typeof updater === 'function' ? updater(message) : updater;
        return { ...message, ...patch };
      }),
    }));
  };

  const reduceAgentEvent = (state, event) => {
    const next = {
      plans: [...state.plans],
      calls: [...state.calls],
      workflow: state.workflow ? { ...state.workflow } : null,
      question: state.question,
      currentStep: state.currentStep || 0,
    };

    switch (event.event) {
      case 'step_started':
        next.currentStep = event.step || next.currentStep;
        break;
      case 'plan':
        next.plans.push({ step: event.step, text: event.text || '' });
        break;
      case 'plan_workflow':
        next.workflow = {
          title: event.title || 'Workflow',
          steps: Array.isArray(event.steps) ? event.steps : [],
          declaredAt: event.step || next.currentStep || 1,
        };
        break;
      case 'tool_call': {
        const queryCount = event.tool === 'search' && Array.isArray(event.args?.queries)
          ? event.args.queries.length
          : 0;
        next.calls.push({
          id: event.id,
          step: event.step,
          tool: event.tool,
          args: event.args || {},
          status: 'running',
          output: queryCount
            ? { batches: [], completed: 0, total: queryCount }
            : null,
        });
        break;
      }
      case 'search_progress':
        next.calls = next.calls.map((call) => {
          if (call.id !== event.id) return call;
          const batches = Array.isArray(call.output?.batches)
            ? [...call.output.batches]
            : [];
          const index = Number.isInteger(event.index) ? event.index : batches.length;
          batches[index] = event.batch;
          const completed = batches.filter((batch) => batch && !batch.pending).length;
          return {
            ...call,
            status: 'running',
            output: {
              batches,
              completed,
              total: event.total || call.output?.total || batches.length,
            },
          };
        });
        break;
      case 'tool_result':
        next.calls = next.calls.map((call) => (
          call.id === event.id
            ? { ...call, status: 'done', output: event.output || null }
            : call
        ));
        break;
      case 'ask_user':
        next.question = event.question || '';
        break;
      default:
        break;
    }

    return next;
  };

  const handleSend = async (text) => {
    const requestAttachments = attachments;
    const msg = (text || input).trim()
      || (requestAttachments.length ? 'Analyze the uploaded file.' : '');

    if (!msg || isBusy || isUploading || !activeModelId) return;

    const existingThread = threadsRef.current.find((thread) => thread.id === activeThreadId);
    const priorAttachmentContext = collectRecentAttachmentContext(existingThread?.messages || []);
    const requestContextAttachments = mergeAttachmentContexts(
      priorAttachmentContext,
      requestAttachments,
    );

    const userMessage = {
      id: createId(),
      role: 'user',
      kind: 'text',
      content: msg,
      attachments: requestAttachments.map(withoutAttachmentText),
      attachmentContext: requestAttachments,
    };
    const agentActivityId = createId();
    const assistantId = createId();
    const historyForAgent = buildHistory(existingThread?.messages || [], userMessage.id);

    let threadId = activeThreadId;
    if (!threadId) {
      threadId = createId();
      const newThread = {
        id: threadId,
        title: deriveTitle(msg),
        messages: [
          userMessage,
          {
            id: agentActivityId,
            role: 'assistant',
            kind: 'agent-activity',
            status: 'active',
            plans: [],
            calls: [],
            workflow: null,
            question: null,
            currentStep: 0,
          },
          {
            id: assistantId,
            role: 'assistant',
            kind: 'text',
            content: '',
          },
        ],
      };
      setThreads((prev) => [newThread, ...prev]);
      setActiveThreadId(threadId);
    } else {
      updateThread(threadId, (thread) => {
        const nextTitle = thread.title === 'New thread' ? deriveTitle(msg) : thread.title;
        return {
          ...thread,
          title: nextTitle,
          messages: [
            ...thread.messages,
            userMessage,
            {
              id: agentActivityId,
              role: 'assistant',
              kind: 'agent-activity',
              status: 'active',
              plans: [],
              calls: [],
              workflow: null,
              question: null,
              currentStep: 0,
            },
            {
              id: assistantId,
              role: 'assistant',
              kind: 'text',
              content: '',
            },
          ],
        };
      });
    }

    setInput('');
    setAttachments([]);
    setUploadError('');
    setBusyThreadId(threadId);
    setStreamingThreadId(threadId);

    let activityState = {
      plans: [],
      calls: [],
      workflow: null,
      question: null,
      currentStep: 0,
    };
    let streamedText = '';
    let answerStarted = false;
    let errored = false;

    const flushActivity = () => {
      updateMessage(threadId, agentActivityId, {
        plans: activityState.plans,
        calls: activityState.calls,
        workflow: activityState.workflow,
        question: activityState.question,
        currentStep: activityState.currentStep,
      });
    };

    try {
      await streamAgent({
        message: msg,
        model: activeModelId,
        temperature,
        attachments: requestContextAttachments,
        history: historyForAgent,
        onEvent: (event) => {
          if (event.event === 'answer_delta') {
            if (!answerStarted) {
              answerStarted = true;
              updateMessage(threadId, agentActivityId, {
                status: 'complete',
                plans: activityState.plans,
                calls: activityState.calls,
                workflow: activityState.workflow,
                question: activityState.question,
                currentStep: activityState.currentStep,
              });
            }
            const chunk = event.text || '';
            streamedText += chunk;
            updateMessage(threadId, assistantId, (current) => ({
              content: `${current.content}${chunk}`,
            }));
            return;
          }

          if (event.event === 'answer_started') {
            return;
          }

          if (event.event === 'done') {
            updateMessage(threadId, agentActivityId, {
              status: 'complete',
            });
            return;
          }

          if (event.event === 'error') {
            errored = true;
            updateMessage(threadId, agentActivityId, {
              status: 'error',
            });
            updateMessage(threadId, assistantId, {
              kind: 'error',
              content: event.error || 'Agent loop failed.',
            });
            return;
          }

          activityState = reduceAgentEvent(activityState, event);
          flushActivity();
        },
      });
    } catch (error) {
      console.error('[agent] stream failed', error);
      errored = true;
      updateMessage(threadId, agentActivityId, { status: 'error' });
      updateMessage(threadId, assistantId, {
        kind: 'error',
        content: error?.message || 'Agent loop failed.',
      });
    }

    setStreamingThreadId(null);
    setBusyThreadId(null);

    if (activityState.question && !streamedText.trim()) {
      updateMessage(threadId, assistantId, {
        kind: 'text',
        content: activityState.question,
      });
    }

    if (!errored && streamedText.trim()) {
      try {
        const plannedTool = await planAgentTools({
          message: msg,
          answer: streamedText,
          model: activeModelId,
          temperature,
        });

        if (plannedTool?.tool === 'google_docs.create') {
          appendMessage(threadId, {
            id: createId(),
            role: 'assistant',
            kind: 'confirm-tool',
            tool: plannedTool.tool,
            title: plannedTool.title || '',
            reason: plannedTool.reason || '',
            available: plannedTool.available !== false,
            sourceMessageId: assistantId,
            sourceContent: streamedText,
            actionsDisabled: false,
          });
        }
      } catch (error) {
        console.error('[agent] post-answer tool plan failed', error);
      }
    }
  };

  const handleSelectThread = (threadId) => {
    setActiveThreadId(threadId);
    setInput('');
  };

  const handleNewThread = () => {
    const id = createId();
    const newThread = { id, title: 'New thread', messages: [] };
    setThreads((prev) => [newThread, ...prev]);
    setActiveThreadId(id);
    setInput('');
    setAttachments([]);
    setUploadError('');
  };

  const handleRemoveThread = (threadId) => {
    setThreads((prev) => {
      const next = prev.filter((thread) => thread.id !== threadId);
      if (threadId === activeThreadId) {
        setActiveThreadId(next[0]?.id ?? null);
        setInput('');
      }
      return next;
    });
    if (threadId === busyThreadId) setBusyThreadId(null);
    if (threadId === streamingThreadId) setStreamingThreadId(null);
  };

  const handleResizeMove = (event) => {
    if (!resizeStateRef.current.active) return;
    const delta = event.clientX - resizeStateRef.current.startX;
    const nextWidth = Math.min(
      MAX_SIDEBAR_WIDTH,
      Math.max(MIN_SIDEBAR_WIDTH, resizeStateRef.current.startWidth + delta),
    );
    setSidebarWidth(nextWidth);
  };

  const handleResizeEnd = () => {
    if (!resizeStateRef.current.active) return;
    resizeStateRef.current.active = false;
    setIsResizingSidebar(false);
    window.removeEventListener('mousemove', handleResizeMove);
    window.removeEventListener('mouseup', handleResizeEnd);
  };

  const handleResizeStart = (event) => {
    event.preventDefault();
    resizeStateRef.current = {
      active: true,
      startX: event.clientX,
      startWidth: sidebarWidth,
    };
    setIsResizingSidebar(true);
    window.addEventListener('mousemove', handleResizeMove);
    window.addEventListener('mouseup', handleResizeEnd);
  };

  const isEmpty = messages.length === 0;
  const notice = bootstrapError
    ? `Unable to load models: ${bootstrapError}`
    : (availableModels.length === 0 ? 'Loading models...' : '');

  const handlePickFiles = () => {
    if (isBusy || isUploading) return;
    fileInputRef.current?.click();
  };

  const handleFilesSelected = async (event) => {
    const files = Array.from(event.target.files || []);
    event.target.value = '';
    if (!files.length) return;

    setIsUploading(true);
    setUploadError('');

    try {
      const data = await extractFiles({ files });
      const nextAttachments = (data?.attachments || []).map((attachment) => ({
        id: createId(),
        ...attachment,
      }));
      setAttachments((current) => [...current, ...nextAttachments]);
    } catch (error) {
      console.error(error);
      setUploadError(error?.message || 'Could not read the uploaded file.');
    } finally {
      setIsUploading(false);
    }
  };

  const handleRemoveAttachment = (attachmentId) => {
    setAttachments((current) => current.filter((attachment) => attachment.id !== attachmentId));
  };

  const handleConfirmTool = async (message) => {
    if (!activeThreadId || message.actionsDisabled) return;

    updateMessage(activeThreadId, message.id, { actionsDisabled: true });
    setBusyThreadId(activeThreadId);

    try {
      const result = await createGoogleDoc({
        title: message.title,
        content: message.sourceContent,
      });

      updateMessage(activeThreadId, message.id, {
        kind: 'tool-result',
        document: result.document,
        content: '',
      });
    } catch (error) {
      console.error(error);
      updateMessage(activeThreadId, message.id, {
        kind: 'error',
        content: error?.message || '',
      });
    } finally {
      setBusyThreadId(null);
    }
  };

  const handleSkipTool = (message) => {
    if (!activeThreadId || message.actionsDisabled) return;
    updateMessage(activeThreadId, message.id, { actionsDisabled: true });
  };

  return (
    <div className="app-shell">
      {sidebarOpen && (
        <Sidebar
          width={sidebarWidth}
          threads={threads}
          activeThreadId={activeThreadId}
          onSelectThread={handleSelectThread}
          onNewThread={handleNewThread}
          onRemoveThread={handleRemoveThread}
          onResizeStart={handleResizeStart}
        />
      )}

      <main className="main-area">
        <Topbar
          title={activeThread?.title}
          isEmpty={isEmpty}
          onToggleSidebar={() => setSidebarOpen((prev) => !prev)}
          onOpenSettings={() => setSettingsOpen(true)}
          activeModelName={activeModelId ?? 'Select'}
        />

        <ChatPanel
          isEmpty={isEmpty}
          input={input}
          onInputChange={setInput}
          onSend={handleSend}
          suggestions={suggestions}
          messages={messages}
          isBusy={isBusy}
          isStreaming={isActiveStreaming}
          availableSearchTargets={availableSearchTargets}
          onConfirmTool={handleConfirmTool}
          onSkipTool={handleSkipTool}
          attachments={attachments}
          uploadError={uploadError}
          isUploading={isUploading}
          onPickFiles={handlePickFiles}
          onRemoveAttachment={handleRemoveAttachment}
          notice={notice}
          messagesEndRef={messagesEndRef}
          textareaRef={textareaRef}
          fileInputRef={fileInputRef}
          onFilesSelected={handleFilesSelected}
        />
        <p className="legal-note">Experimental research interface. Not legal advice.</p>
      </main>
      <SettingsModal
        open={settingsOpen}
        onClose={() => setSettingsOpen(false)}
        modelOptions={availableModels}
        activeModelId={activeModelId}
        onSelectModel={setActiveModelId}
        temperature={temperature}
        onTemperatureChange={(value) => {
          if (!Number.isFinite(value)) return;
          const clamped = Math.min(2, Math.max(0, value));
          setTemperature(Number(clamped.toFixed(1)));
        }}
        maxTokens={maxTokens}
        onMaxTokensChange={(value) => {
          if (value === null) {
            setMaxTokens(null);
            return;
          }
          if (!Number.isFinite(value) || value < 1) return;
          setMaxTokens(Math.floor(value));
        }}
      />
    </div>
  );
}
