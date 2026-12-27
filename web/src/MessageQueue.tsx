import { useAuiState } from "@assistant-ui/react";
import { useAgUiInterrupts } from "@assistant-ui/react-ag-ui";
import { useEffect, useEffectEvent, type Dispatch, type SetStateAction } from "react";

import { ActionButton } from "./ActionButton";
import "./MessageQueue.css";

export const QUEUE_LIMIT = 2;

export type QueuedMessage = {
  id: number;
  text: string;
  draft?: string;
};

export function ComposerSubmit({ queueing, disabled }: { queueing: boolean; disabled: boolean }) {
  const available = useAuiState((state) => queueing
    ? Boolean(state.composer.text.trim())
    : state.composer.canSend && !state.thread.isRunning);
  // Both click and Enter go through the form's checks and retry bookkeeping.
  return (
    <button type="submit" disabled={disabled || !available}
      className={queueing ? "send-button queue-button" : "send-button"}
      aria-label={queueing ? "Queue message" : "Send message"}>
      {queueing ? "Queue" : (
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M12 19V5M6.5 10.5 12 5l5.5 5.5" />
        </svg>
      )}
    </button>
  );
}

export function MessageQueue({
  messages, setMessages, paused, blocked, onSend, focusComposer,
}: {
  messages: QueuedMessage[];
  setMessages: Dispatch<SetStateAction<QueuedMessage[]>>;
  paused: boolean;
  blocked: boolean;
  onSend: (message: QueuedMessage) => void;
  focusComposer: () => void;
}) {
  // After recovery the runtime mounts empty before history loading starts.
  // Appending with no parent would hide the earlier conversation.
  const busy = useAuiState(({ thread }) =>
    !thread.messages.length || thread.isRunning || thread.isLoading || thread.isDisabled);
  const interrupts = useAgUiInterrupts();
  const editing = messages.some((message) => message.draft !== undefined);
  const next = messages[0];
  const ready = !blocked && !busy && !editing && !interrupts.length;

  // RUN_FINISHED can precede the runtime releasing the current turn. Wait for
  // both, and let an edit or Stop invalidate a pending send before it starts.
  const sendNext = useEffectEvent(() => {
    if (ready && !paused) onSend(next);
  });
  useEffect(() => {
    if (!ready || paused) return;
    const timer = window.setTimeout(sendNext, 0);
    return () => window.clearTimeout(timer);
  }, [ready, paused, next]);

  useEffect(() => {
    // Unsent text stays in this tab, including in Private chats.
    const warn = (event: BeforeUnloadEvent) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, []);

  function replace(item: QueuedMessage) {
    setMessages((current) => current.map((message) => message.id === item.id ? item : message));
  }

  return (
    <section className="message-queue" aria-label="Message queue">
      <div className="message-queue-heading">
        <span role="status">
          {paused ? "Queue paused" : messages.length === QUEUE_LIMIT ? "Queue full" : "Queued"}
          {" · "}{messages.length} of {QUEUE_LIMIT}
        </span>
        {paused && (
          <ActionButton variant="primary" disabled={!ready} onClick={() => onSend(next)}>
            Resume queue
          </ActionButton>
        )}
      </div>
      <ol>
        {messages.map(({ id, text, draft }, index) => {
          const number = index + 1;
          const cancel = () => {
            replace({ id, text });
            focusComposer();
          };
          const save = () => {
            if (!draft?.trim()) return;
            replace({ id, text: draft.trim() });
            focusComposer();
          };
          return (
            <li key={id}>
              <span className="message-queue-position" aria-hidden="true">{number}</span>
              {draft === undefined ? (
                <>
                  <span className="message-queue-text" title={text}>{text}</span>
                  <ActionButton aria-label={`Edit queued message ${number}`} disabled={editing}
                    onClick={() => replace({ id, text, draft: text })}>Edit</ActionButton>
                  <ActionButton variant="danger" aria-label={`Remove queued message ${number}`}
                    onClick={() => setMessages((current) => current.filter((item) => item.id !== id))}>
                    Remove
                  </ActionButton>
                </>
              ) : (
                <>
                  <textarea autoFocus rows={2} value={draft} aria-label={`Queued message ${number}`}
                    onChange={(event) => replace({ id, text, draft: event.target.value })}
                    onKeyDown={(event) => {
                      if (event.nativeEvent.isComposing || event.shiftKey) return;
                      if (event.key !== "Escape" && event.key !== "Enter") return;
                      event.preventDefault();
                      if (event.key === "Escape") cancel();
                      else save();
                    }} />
                  <ActionButton variant="primary" disabled={!draft.trim()} onClick={save}>Save</ActionButton>
                  <ActionButton onClick={cancel}>Cancel</ActionButton>
                </>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
