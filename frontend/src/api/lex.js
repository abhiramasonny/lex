async function parseError(response) {
  try {
    const data = await response.json();
    return data?.error || response.statusText;
  } catch {
    return response.statusText;
  }
}

export async function fetchBootstrap() {
  const response = await fetch('/api/bootstrap');
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return response.json();
}

/**
 * Extract multiple search queries from a single message
 * Returns an array of search queries with different angles
 */
export async function extractSearchStatements({ message, model, temperature, maxQueries }) {
  const payload = { message, model, temperature };
  if (Number.isFinite(maxQueries)) {
    payload.max_queries = maxQueries;
  }

  const response = await fetch('/api/extract-search-statements', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

/**
 * Run multiple searches in parallel
 * Each search is independent and can target different backends
 */
export async function runSearchBatch({ queries }) {
  const response = await fetch('/api/tools/source/batch', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ queries }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

/**
 * Run iterative legal research planning + parallel tool execution.
 * The backend decides how many rounds and tool calls are useful within caps.
 */
export async function runResearchAgent({
  message,
  model,
  temperature,
  attachments,
  history,
  maxRounds,
  maxTotalQueries,
  maxQueriesPerRound,
}) {
  const payload = { message, model, temperature, attachments, history };
  if (Number.isFinite(maxRounds)) {
    payload.max_rounds = maxRounds;
  }
  if (Number.isFinite(maxTotalQueries)) {
    payload.max_total_queries = maxTotalQueries;
  }
  if (Number.isFinite(maxQueriesPerRound)) {
    payload.max_queries_per_round = maxQueriesPerRound;
  }

  const response = await fetch('/api/research-agent', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

export async function streamResearchAgent({
  message,
  model,
  temperature,
  attachments,
  history,
  resume,
  userDecision,
  maxRounds,
  maxTotalQueries,
  maxQueriesPerRound,
  onEvent,
}) {
  const payload = { message, model, temperature, attachments, history, stream: true };
  if (resume) {
    payload.resume = resume;
  }
  if (userDecision) {
    payload.user_decision = userDecision;
  }
  if (Number.isFinite(maxRounds)) {
    payload.max_rounds = maxRounds;
  }
  if (Number.isFinite(maxTotalQueries)) {
    payload.max_total_queries = maxTotalQueries;
  }
  if (Number.isFinite(maxQueriesPerRound)) {
    payload.max_queries_per_round = maxQueriesPerRound;
  }

  const response = await fetch('/api/research-agent', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  if (!response.body) {
    return null;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  let finalEvent = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      onEvent?.(event);
      if (event.event === 'done') {
        finalEvent = event;
      }
      if (event.event === 'error') {
        throw new Error(event.error || 'Research agent failed.');
      }
    }
  }

  if (buffer.trim()) {
    const event = JSON.parse(buffer);
    onEvent?.(event);
    if (event.event === 'done') {
      finalEvent = event;
    }
    if (event.event === 'error') {
      throw new Error(event.error || 'Research agent failed.');
    }
  }

  return finalEvent;
}

/**
 * Run the pure model-driven agent loop.
 * The backend streams NDJSON events: started, step_started, plan, tool_call,
 * tool_result, ask_user, answer_started, answer_delta, done, error.
 * The frontend just renders events. No workflow knowledge required.
 */
export async function streamAgent({
  message,
  model,
  temperature,
  attachments,
  history,
  onEvent,
}) {
  const response = await fetch('/api/agent', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      message,
      model,
      temperature,
      attachments,
      history,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  if (!response.body) {
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const flushLine = (line) => {
    if (!line.trim()) return;
    let event;
    try {
      event = JSON.parse(line);
    } catch (error) {
      console.warn('[agent] could not parse event line', line, error);
      return;
    }
    onEvent?.(event);
    if (event.event === 'error') {
      throw new Error(event.error || 'Agent loop failed.');
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';
    for (const line of lines) {
      flushLine(line);
    }
  }

  if (buffer.trim()) {
    flushLine(buffer);
  }
}

export async function extractFiles({ files }) {
  const formData = new FormData();
  for (const file of files) {
    formData.append('files', file);
  }

  const response = await fetch('/api/files/extract', {
    method: 'POST',
    body: formData,
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

export async function planAgentTools({ message, answer, model, temperature }) {
  const response = await fetch('/api/agent-tools/plan', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      message,
      answer,
      model,
      temperature,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

export async function createGoogleDoc({ title, content }) {
  const response = await fetch('/api/agent-tools/google-docs/create', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ title, content }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  return response.json();
}

export async function streamCompletion({
  message,
  model,
  temperature,
  maxTokens,
  history,
  searchResults,
  attachments,
  answerPlan,
  onChunk,
  onStatus,
}) {
  const response = await fetch('/api/complete', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify({
      message,
      model,
      temperature,
      max_tokens: typeof maxTokens === 'number' ? maxTokens : null,
      history,
      search_results: searchResults,
      attachments,
      answer_plan: answerPlan || {},
      stream_events: true,
    }),
  });

  if (!response.ok) {
    throw new Error(await parseError(response));
  }

  if (!response.body) {
    const text = await response.text();
    if (text) onChunk(text);
    return;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split('\n');
    buffer = lines.pop() || '';

    for (const line of lines) {
      if (!line.trim()) continue;
      const event = JSON.parse(line);
      if (event.event === 'answer_delta') {
        if (event.text) onChunk(event.text);
        continue;
      }
      onStatus?.(event);
      if (event.event === 'error') {
        throw new Error(event.error || 'Completion failed.');
      }
    }
  }

  if (buffer.trim()) {
    const event = JSON.parse(buffer);
    if (event.event === 'answer_delta') {
      if (event.text) onChunk(event.text);
    } else {
      onStatus?.(event);
      if (event.event === 'error') {
        throw new Error(event.error || 'Completion failed.');
      }
    }
  }
}
