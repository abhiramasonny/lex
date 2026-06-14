import {
  FilePlus2,
  FileText,
  Paperclip,
  X,
} from 'lucide-react';
import MessageContent from './MessageContent';
import AgentActivity from './AgentActivity';

export default function ChatPanel({
  isEmpty,
  input,
  onInputChange,
  onSend,
  suggestions,
  messages,
  isBusy,
  isStreaming,
  availableSearchTargets,
  onConfirmTool,
  onSkipTool,
  attachments,
  uploadError,
  isUploading,
  onPickFiles,
  onRemoveAttachment,
  notice,
  messagesEndRef,
  textareaRef,
  fileInputRef,
  onFilesSelected,
}) {
  const handleEmptyKeyDown = (event) => {
    if (event.key === 'Enter' && !isBusy) {
      event.preventDefault();
      onSend();
    }
  };

  const handleChatKeyDown = (event) => {
    if (event.key === 'Enter' && !event.shiftKey && !isBusy) {
      event.preventDefault();
      onSend();
    }
  };

  const hasDraft = input.trim() || attachments.length > 0;

  const renderAttachmentTray = () => (
    <>
      {attachments.length > 0 && (
        <div className="attachment-tray">
          {attachments.map((attachment) => (
            <div key={attachment.id} className="attachment-chip">
              <FileText size={14} aria-hidden="true" />
              <span className="attachment-name">{attachment.name}</span>
              <button
                className="attachment-remove"
                type="button"
                onClick={() => onRemoveAttachment(attachment.id)}
                aria-label={`Remove ${attachment.name}`}
                disabled={isBusy || isUploading}
              >
                <X size={13} aria-hidden="true" />
              </button>
            </div>
          ))}
        </div>
      )}
      {uploadError && <div className="upload-error">{uploadError}</div>}
    </>
  );

  const renderMessageAttachments = (message) => {
    if (!message.attachments?.length) return null;

    return (
      <div className="message-attachments">
        {message.attachments.map((attachment) => (
          <div key={attachment.id || attachment.name} className="message-attachment">
            <FileText size={13} aria-hidden="true" />
            <span>{attachment.name}</span>
          </div>
        ))}
      </div>
    );
  };

  const renderSources = (message) => {
    const sources = message.sources || {};
    const errors = message.errors || [];
    const targets = (availableSearchTargets?.length
      ? availableSearchTargets
      : Object.keys(sources || {}));

    const hasAny = targets.some((target) => sources?.[target]?.length);
    if (!hasAny && !errors.length) {
      return <p className="sources-empty">No results.</p>;
    }

    return (
      <div className="sources-list">
        {targets.map((target) => {
          const items = sources?.[target] || [];
          if (!items.length) return null;
          return (
            <div key={target} className="sources-group">
              <div className="sources-title">
                Source: <span>{target}</span>
              </div>
              {items.map((item, index) => (
                <a
                  key={`${target}-${index}`}
                  className="sources-link"
                  href={item.ui_url}
                  target="_blank"
                  rel="noreferrer"
                  title="Open source in new tab"
                >
                  {item.ui_text}
                </a>
              ))}
            </div>
          );
        })}
        {errors.length > 0 && (
          <div className="sources-warning">
            {errors.length} research tool{errors.length === 1 ? '' : 's'} returned no results.
          </div>
        )}
      </div>
    );
  };

  const renderAssistantBody = (message) => {
    switch (message.kind) {
      case 'agent-activity':
        return (
          <AgentActivity
            status={message.status}
            plans={message.plans}
            calls={message.calls}
            workflow={message.workflow}
            question={message.question}
            currentStep={message.currentStep}
          />
        );
      case 'sources':
        return renderSources(message);
      case 'confirm-tool':
        return (
          <div className="confirm-search">
            <p className="confirm-text">{message.reason}</p>
            <div className="confirm-query-row">
              <span className="confirm-target">google_docs</span>
              <code className="confirm-query">{message.title}</code>
            </div>
            {!message.available && (
              <p className="tool-warning">
                Google Docs is not configured on the app server yet.
              </p>
            )}
            <div className="confirm-actions">
              <button
                className="confirm-primary"
                type="button"
                onClick={() => onConfirmTool(message)}
                disabled={message.actionsDisabled || !message.available}
              >
                <FilePlus2 size={14} aria-hidden="true" />
                Create Google Doc
              </button>
              <button
                className="confirm-secondary"
                type="button"
                onClick={() => onSkipTool(message)}
                disabled={message.actionsDisabled}
              >
                Skip
              </button>
            </div>
          </div>
        );
      case 'tool-result':
        return (
          <div className="tool-result">
            <FilePlus2 size={16} aria-hidden="true" />
            <a href={message.document.url} target="_blank" rel="noreferrer">
              {message.document.title}
            </a>
          </div>
        );
      case 'analyzing':
        return <p className="system-text">{message.content}</p>;
      case 'error':
        return <p className="error-text">{message.content}</p>;
      default:
        return <MessageContent content={message.content} />;
    }
  };

  return (
    <>
      <div className="chat-scroll">
        {isEmpty ? (
          <div className="empty-state">
            <div className="empty-input-wrapper">
              {renderAttachmentTray()}
              <div className="empty-input-container">
                <input
                  className="empty-input"
                  type="text"
                  placeholder={isBusy ? 'Please wait...' : 'Research anything...'}
                  value={input}
                  onChange={(event) => onInputChange(event.target.value)}
                  onKeyDown={handleEmptyKeyDown}
                  disabled={isBusy}
                />
                <button
                  className="empty-attach-btn"
                  type="button"
                  onClick={onPickFiles}
                  disabled={isBusy || isUploading}
                  aria-label="Attach files"
                  title="Attach files"
                >
                  <Paperclip size={17} aria-hidden="true" />
                </button>
                <div className="input-line" />
                <div className="input-line-active" />
              </div>
              <div className="empty-hint">
                {isUploading
                  ? 'Reading file...'
                  : 'Press Enter to search case law, statutes, and legal standards'}
              </div>
              {notice && <div className="empty-notice">{notice}</div>}
              <div className="suggestions-row">
                {suggestions.map((suggestion, index) => (
                  <button
                    key={index}
                    className="suggestion-chip"
                    onClick={() => onSend(suggestion)}
                    disabled={isBusy}
                  >
                    {suggestion}
                  </button>
                ))}
              </div>
            </div>
          </div>
        ) : (
          <div className="messages-container">
            {messages.map((message) => (
              <div key={message.id} className={`message anim-fade-up ${message.role}`}>
                {message.role === 'user' ? (
                  <div className="user-bubble">
                    <div>{message.content}</div>
                    {renderMessageAttachments(message)}
                  </div>
                ) : (
                  <div className="assistant-msg">
                    <div className="assistant-label">{message.role === 'system' ? 'System' : 'Lex'}</div>
                    {renderAssistantBody(message)}
                  </div>
                )}
              </div>
            ))}
            {isStreaming && (
              <div className="message assistant anim-fade-up">
                <div className="assistant-msg">
                  <div className="assistant-label">Lex</div>
                  <div className="typing-dots"><span /><span /><span /></div>
                </div>
              </div>
            )}
            <div ref={messagesEndRef} />
          </div>
        )}
      </div>

      {!isEmpty && (
        <div className="input-area">
          <div className="input-wrapper">
            {renderAttachmentTray()}
            <textarea
              ref={textareaRef}
              className="chat-input-field"
              value={input}
              onChange={(event) => onInputChange(event.target.value)}
              onKeyDown={handleChatKeyDown}
              placeholder={isBusy ? 'Please wait...' : 'Follow up...'}
              rows={1}
              disabled={isBusy}
            />
            <button
              className="attach-btn"
              type="button"
              onClick={onPickFiles}
              disabled={isBusy || isUploading}
              aria-label="Attach files"
              title="Attach files"
            >
              <Paperclip size={16} aria-hidden="true" />
            </button>
            <button
              className={`send-btn ${hasDraft && !isBusy && !isUploading ? 'active' : ''}`}
              onClick={() => onSend()}
              disabled={!hasDraft || isBusy || isUploading}
            >
              <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5" strokeLinecap="round" strokeLinejoin="round">
                <line x1="12" y1="19" x2="12" y2="5" /><polyline points="5 12 12 5 19 12" />
              </svg>
            </button>
          </div>
        </div>
      )}
      <input
        ref={fileInputRef}
        className="file-input"
        type="file"
        multiple
        accept=".pdf,.docx,.txt,.md,.csv,.tsv,.json,.rtf,text/*,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        onChange={onFilesSelected}
      />
    </>
  );
}
