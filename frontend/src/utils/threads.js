export function deriveTitle(text) {
  const clean = text.trim().replace(/\s+/g, ' ');
  if (clean.length <= 42) return clean;
  return clean.slice(0, 39) + '...';
}

const STORAGE_KEY = 'lex.chat.v1';

function stripTransientThreadState(thread) {
  return {
    id: thread.id,
    title: thread.title,
    messages: (thread.messages || []).map((message) => {
      const safeMessage = { ...message };
      delete safeMessage.sourceContent;
      delete safeMessage.attachmentContext;
      return safeMessage;
    }),
    pendingRequest: null,
  };
}

export function loadChatState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return null;

    const parsed = JSON.parse(raw);
    if (!parsed || !Array.isArray(parsed.threads)) return null;

    return {
      threads: parsed.threads.map(stripTransientThreadState),
      activeThreadId: parsed.activeThreadId || parsed.threads[0]?.id || null,
      input: typeof parsed.input === 'string' ? parsed.input : '',
      sidebarOpen: typeof parsed.sidebarOpen === 'boolean' ? parsed.sidebarOpen : true,
      sidebarWidth: Number.isFinite(parsed.sidebarWidth) ? parsed.sidebarWidth : 240,
      activeModelId: parsed.activeModelId || null,
      temperature: Number.isFinite(parsed.temperature) ? parsed.temperature : 0.0,
      maxTokens: Number.isFinite(parsed.maxTokens) ? parsed.maxTokens : null,
    };
  } catch (error) {
    console.warn('[Lex] Could not load saved chat state', error);
    return null;
  }
}

export function saveChatState(state) {
  try {
    const payload = {
      threads: state.threads.map(stripTransientThreadState),
      activeThreadId: state.activeThreadId,
      input: state.input,
      sidebarOpen: state.sidebarOpen,
      sidebarWidth: state.sidebarWidth,
      activeModelId: state.activeModelId,
      temperature: state.temperature,
      maxTokens: state.maxTokens,
    };

    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch (error) {
    console.warn('[Lex] Could not save chat state', error);
  }
}
