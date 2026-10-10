// React hooks manage changing UI data, run work after rendering, and hold DOM references.
// The lucide-react imports below are reusable SVG icon components.
import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { AlertTriangle, Bot, ChevronDown, ChevronUp, Heart, Send, Stethoscope } from 'lucide-react';

// Store the backend's conversation ID in this browser so later requests can continue it.
// This stores only the ID; the visible message list below starts fresh on a page reload.
const SESSION_KEY = 'medai-session-id';
// Vite supplies this optional backend URL. An empty value uses the page's own origin.
// Remove a trailing slash because the request path already starts with one.
const API_BASE_URL = (import.meta.env.VITE_API_URL || '').replace(/\/$/, '');

// Give messages and tool steps stable IDs so React can track each item in a list.
// Use the browser's UUID generator when available, with a timestamp/random fallback.
function makeId() {
  return crypto.randomUUID?.() ?? `${Date.now()}-${Math.random()}`;
}

// The backend streams Server-Sent Events (SSE): named events with JSON data.
// Parse one complete frame, combining any data lines before decoding the JSON.
// Frames without both an event name and data are ignored; invalid JSON throws and
// is handled by handleSend's catch block.
function parseSseFrame(frame) {
  const lines = frame.split(/\r?\n/);
  const event = lines.find((line) => line.startsWith('event:'))?.slice(6).trim();
  const data = lines.filter((line) => line.startsWith('data:')).map((line) => line.slice(5).trim()).join('\n');
  return event && data ? { event, data: JSON.parse(data) } : null;
}

// Turn the different tool-result shapes into short descriptions for ToolTrace.
// The first matching branch wins; unknown result shapes get a generic completion label.
function summaryFor(result = {}) {
  if (result.deferred) return 'Waiting for an earlier tool result';
  if (result.matched) {
    const names = result.matched
      .map((item) => item.name || item.phrase)
      .filter(Boolean)
      .join(', ');
    const detail = names ? ` (${names})` : '';
    return `${result.matched.length} symptom${result.matched.length === 1 ? '' : 's'} matched${detail}`;
  }
  if (result.candidates) {
    const names = result.candidates
      .map((item) => item.name)
      .filter(Boolean)
      .join(', ');
    const detail = names ? ` (${names})` : '';
    return `${result.candidates.length} candidate${result.candidates.length === 1 ? '' : 's'} ranked${detail}`;
  }
  if (result.specialties) return result.specialties.map((item) => item.name).join(', ') || 'No specialty found';
  if (result.name) return result.name;
  if (result.error) return result.error;
  return 'Completed';
}

// Collapsible list of the backend tools used during the current response.
// `activity` comes from App (a prop); `open` belongs only to this component.
function ToolTrace({ activity }) {
  const [open, setOpen] = useState(false);
  // Returning null renders nothing when there are no tool steps to show.
  if (!activity.length) return null;
  return (
    <section className="mx-auto w-full max-w-[85%] rounded-xl border border-slate-200 bg-white/80 p-3 text-xs text-slate-600 shadow-sm">
      <button type="button" onClick={() => setOpen((value) => !value)} className="flex w-full items-center justify-between font-semibold text-slate-700">
        <span>Engine activity · {activity.length} step{activity.length === 1 ? '' : 's'}</span>
        {open ? <ChevronUp className="h-4 w-4" /> : <ChevronDown className="h-4 w-4" />}
      </button>
      {/* Conditional rendering: show details only when the user expands the list.
          Each step shows its result summary, or "Running…" while awaiting a result. */}
      {open && 
        <div className="mt-3 space-y-2">
          {activity.map((item) => 
            <div key={item.id} className="rounded-lg bg-slate-50 p-2">
              <div className="font-mono font-semibold text-teal-700">{item.name}</div>
              <div>{item.result ? summaryFor(item.result) : 'Running…'}</div>
            </div>)
          }
          </div>}
    </section>
  );
}

// Display a backend alert as a separate card in the conversation.
// The level selects red emergency styling or amber urgent styling. The live-region
// setting asks screen readers to announce emergencies immediately and other alerts politely.
function AlertCard({ alert }) {
  const emergency = alert.level === 'emergency';
  return <div role="alert" aria-live={emergency ? 'assertive' : 'polite'} className={`mx-auto flex w-full max-w-[85%] gap-3 rounded-2xl border p-4 text-sm shadow-sm ${emergency ? 'border-red-500 bg-red-100 text-red-900' : 'border-amber-400 bg-amber-50 text-amber-950'}`}><AlertTriangle className={`mt-0.5 h-5 w-5 shrink-0 ${emergency ? 'text-red-700' : 'text-amber-700'}`} /><div><strong>{emergency ? 'Emergency alert' : 'Urgent alert'}: </strong>{alert.message}</div></div>;
}

// Main chat component: owns the conversation, sends requests, and renders the page.
// Flow: submit text -> stream backend events -> update state -> React refreshes the UI.
export default function App() {
  // State updates trigger a render. Messages include user/bot text and alert objects;
  // activity holds tool steps; input is the textarea value; isSending tracks the request.
  const [messages, setMessages] = useState([{ id: 'welcome', sender: 'bot', text: 'Welcome to MedAi Clinic! How can I help you today?', isWelcome: true }]);
  const [activity, setActivity] = useState([]);
  const [input, setInput] = useState('');
  const [isSending, setIsSending] = useState(false);
  // Refs give direct access to DOM elements without causing renders when they change.
  // One marks the bottom of the conversation; the other points to the textarea.
  const chatEndRef = useRef(null);
  const inputRef = useRef(null);

  // Resize before the browser paints so typing does not visibly jump between heights.
  // This runs on mount and whenever input changes (the dependency array is [input]).
  useLayoutEffect(() => {
    const textarea = inputRef.current;
    const resize = () => {
      // Reset first so deleting text can shrink the box; scrollHeight measures its content.
      // The CSS max-height caps its growth, after which the textarea scrolls internally.
      textarea.style.height = 'auto';
      textarea.style.height = `${textarea.scrollHeight + 2}px`;
    };
    resize();
    let previousWidth = textarea.clientWidth;
    // Width changes can wrap text onto new lines even when the input text is unchanged.
    // Watch only width changes to avoid a resize loop caused by changing height ourselves.
    const observer = new ResizeObserver(() => {
      if (textarea.clientWidth !== previousWidth) {
        previousWidth = textarea.clientWidth;
        resize();
      }
    });
    observer.observe(textarea);
    // Cleanup stops watching when the effect reruns or this component unmounts.
    return () => observer.disconnect();
  }, [input]);

  // After chat content or request status changes, scroll the bottom marker into view.
  useEffect(() => {
    // Effects may return only a cleanup function; do not implicitly return the
    // value of scrollIntoView (or a Promise) from this callback.
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, activity, isSending]);
  // Functional updates read the latest state, including when several streamed events
  // arrive close together. Copy the array instead of mutating React's existing state.
  const addMessage = (message) => setMessages((current) => [...current, { id: makeId(), ...message }]);

  // Translate the backend's event names into UI updates. payload is the parsed JSON.
  // tool_call adds a pending step; tool_result fills in the earliest pending step
  // with the same tool name, since a tool may be called more than once.
  const handleEvent = (event, payload) => {
    if (event === 'tool_call') setActivity((current) => [...current, { id: makeId(), name: payload.name, args: payload.args, result: null }]);
    else if (event === 'tool_result') setActivity((current) => {
      const index = current.findIndex((item) => item.name === payload.name && !item.result);
      return index < 0 ? current : current.map((item, itemIndex) => itemIndex === index ? { ...item, result: payload.result } : item);
    });
    // Alerts become cards; assistant messages clear the current tool activity list.
    else if (event === 'alert') addMessage({ sender: 'alert', alert: payload });
    else if (event === 'message') {
      setActivity([]);
      addMessage({ sender: 'bot', text: payload.text });
    }
    // Backend errors become styled bot messages. A done event saves the session ID
    // for the next request; isSending is reset when the stream finishes in handleSend.
    else if (event === 'error') addMessage({ sender: 'bot', text: payload.message || 'The assistant could not complete that request.', isError: true });
    else if (event === 'done' && payload.session_id) localStorage.setItem(SESSION_KEY, payload.session_id);
  };

  // Form submission handler shared by the send button and the Enter-key shortcut.
  const handleSend = async (event) => {
    // Prevent the browser's normal form navigation; reject blank or duplicate submissions.
    event.preventDefault();
    const message = input.trim();
    if (!message || isSending) return;
    // Show the user's message immediately, clear the composer, and enter the waiting state.
    addMessage({ sender: 'user', text: message });
    setInput('');
    setActivity([]);
    setIsSending(true);

    try {
      // Send JSON with the text and saved session ID (null for a new conversation).
      // fetch resolves once response headers arrive; the response body is read below.
      const response = await fetch(`${API_BASE_URL}/api/chat`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message, session_id: localStorage.getItem(SESSION_KEY) }),
      });
      if (!response.ok || !response.body) throw new Error(`Request failed (${response.status})`);

      // Network chunks do not necessarily contain whole events or whole characters.
      // TextDecoder preserves split UTF-8 characters; buffer preserves incomplete frames.
      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = '';

      
      // Keep reading until the server closes the stream. SSE frames end with a blank line.
      while (true) {
        const { done, value } = await reader.read();
        buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
        const frames = buffer.split(/\r?\n\r?\n/);
        // Keep the last piece for the next chunk; only earlier pieces are complete frames.
        buffer = frames.pop() || '';
        for (const frame of frames) {
          const parsed = parseSseFrame(frame);
          if (parsed) handleEvent(parsed.event, parsed.data);
        }
        if (done) break;
      }
    } catch (error) {
      // Network, HTTP, or parsing failures are shown inside the conversation.
      addMessage({ sender: 'bot', text: `Connection error: ${error.message}. Make sure the FastAPI server is running.`, isError: true });
    } finally {
      // Always re-enable the composer, whether the request succeeded or failed.
      setIsSending(false);
    }
  };

  // JSX describes the UI. Tailwind className utilities control layout, colors, and spacing.
  // The outer wrapper centers a fixed-height panel; its main area scrolls independently.
  return <div className="flex min-h-screen w-full items-center justify-center bg-gradient-to-tr from-[#34D355] via-[#6EE7B7] to-[#93C5FF] p-4 font-sans antialiased selection:bg-[#B2DFDB]">
      <div className="relative flex h-[85vh] w-full max-w-5xl flex-col overflow-hidden rounded-3xl border border-white/50 bg-[#E2E8F0] shadow-xl">
        {/* Branding and a static status label; "Online" does not check backend availability. */}
        <header className="flex items-center justify-between border-b border-gray-100/50 bg-white p-4">
          <div className="flex items-center gap-2">
            <div className="relative -ml-1 flex h-14 w-14 items-center justify-center rounded-full border border-emerald-200 bg-[#E8F5E9] shadow-lg ring-4 ring-white motion-safe:animate-heart-float">
              <Heart className="h-7 w-7 fill-emerald-400/30 text-emerald-500" />
            </div>
            <div>
              <h1 className="text-base font-bold tracking-tight text-slate-800">MedAi Clinic</h1>
              <p className="flex items-center gap-1 text-xs font-medium text-emerald-600"><span className="inline-block h-1.5 w-1.5 rounded-full bg-emerald-500" /> Online Health Guide</p>
            </div>
          </div>
        </header>
        <main className="flex-1 space-y-4 overflow-y-auto p-4">
          {/* Render each message with its stable key. Alerts use AlertCard; bot bubbles
              sit on the left and user bubbles on the right. isError changes bot colors. */}
          {messages.map((message) => {
            if (message.sender === 'alert')
                return <AlertCard key={message.id} alert={message.alert} />;
            const isBot = message.sender === 'bot';
            return <div key={message.id} className={`flex max-w-[85%] items-end gap-2.5 ${isBot ? 'mr-auto' : 'ml-auto flex-row-reverse'}`}>
                {isBot &&
                  <div className="flex h-7 w-7 shrink-0 items-center justify-center rounded-full border border-sky-100 bg-[#E1F5FE]">
                    <Bot className="h-4 w-4 text-sky-600" />
                  </div>
                }
                <div className={`rounded-2xl p-3.5 text-sm font-semibold shadow-sm ${isBot ? (message.isError ? 'bg-red-100 text-red-950' : 'rounded-bl-none border border-sky-200/40 bg-gradient-to-br from-[#E0F2FE] to-[#BAE6FD] text-sky-950') : 'rounded-br-none bg-gradient-to-br from-[#2DD4BF] to-[#0D9488] text-white'}`}>
                  <p className="whitespace-pre-line leading-relaxed">{message.text}</p>
                </div>
              </div>;
          })}
          
          {/* Tool progress and the waiting indicator update while the response streams. */}
          <ToolTrace activity={activity} />
          {isSending && 
            <div className="flex items-center gap-2 text-sm font-medium text-slate-500">
              <Stethoscope className="h-4 w-4 animate-pulse" /> 
              Consulting the triage engine…
            </div>}
            {/* Empty scroll target used by the auto-scroll effect above. */}
            <div ref={chatEndRef} />
        </main>
        <footer className="shrink-0 border-t border-gray-100/40 bg-white p-3">
          {/* Controlled textarea: state supplies value and onChange updates that state.
              Enter submits, Shift+Enter adds a newline, and IME composition is left alone
              so entering characters with an input method does not accidentally submit.
              requestSubmit routes the keyboard shortcut through the form's onSubmit. */}
          <form onSubmit={handleSend} className="relative flex items-center">
            <textarea ref={inputRef} rows={1} aria-label="Message" value={input} onChange={(event) => setInput(event.target.value)} onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
                event.preventDefault();
                event.currentTarget.form.requestSubmit();
              }
            }} placeholder="Describe your symptoms..." disabled={isSending} className="max-h-[40vh] w-full resize-none overflow-y-auto rounded-3xl border border-slate-200 bg-white py-3 pl-4 pr-12 text-sm font-medium text-slate-700 placeholder-slate-400 shadow-inner transition-colors focus:border-[#00BFA5] focus:outline-none focus:ring-4 focus:ring-teal-50 disabled:cursor-not-allowed disabled:bg-slate-100" />
            {/* Disable sending for blank text or while a request is still in progress.
                aria-label gives the icon-only button an accessible name. */}
            <button type="submit" aria-label="Send message" disabled={!input.trim() || isSending} className="absolute bottom-1.5 right-1.5 flex items-center justify-center rounded-full bg-[#00BFA5] p-2 text-white transition-all hover:bg-[#00a892] disabled:opacity-40">
            <Send className="h-4 w-4" /></button>
          </form>
          <p className="mt-2 text-center text-[11px] text-slate-400">Portfolio demonstration only — not a substitute for professional medical assessment.</p>
        </footer>
      </div>
    </div>
  ;
}
