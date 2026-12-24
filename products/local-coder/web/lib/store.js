// Past chats live only in this browser (localStorage). Every access is wrapped, because storage can be missing,
// full or blocked (private windows, previews). The page works without it; chats are then not kept.
const LIST = 'lc-chats-v1', EVENTS = 'lc-chat-events-v1:', MAX_CHATS = 40;

function read(key, fallback) {
  try { const raw = localStorage.getItem(key); return raw ? JSON.parse(raw) : fallback; } catch { return fallback; }
}
function write(key, value) {
  try { localStorage.setItem(key, JSON.stringify(value)); return true; } catch { return false; }
}

export const loadChats = () => { const list = read(LIST, []); return Array.isArray(list) ? list : []; };
export function saveChats(chats) {
  const kept = chats.slice(0, MAX_CHATS);
  for (const old of chats.slice(MAX_CHATS)) try { localStorage.removeItem(EVENTS + old.id); } catch {}
  write(LIST, kept);
}
export const loadEvents = id => { const list = read(EVENTS + id, []); return Array.isArray(list) ? list : []; };

const cut = (text, limit) => (typeof text === 'string' && text.length > limit ? text.slice(0, limit) + '\n… (shortened in this browser copy)' : text);
// Keep what the transcript needs and shorten long tool output, so many chats fit in the storage quota.
function compact(events) {
  return events.filter(e => e.type !== 'usage' && e.type !== 'context').map(e =>
    e.type === 'tool_result' ? { ...e, content: cut(e.content, 6000) }
      : e.type === 'thinking' ? { ...e, text: cut(e.text, 4000) }
        : e.type === 'diff' ? { ...e, text: cut(e.text, 20000) } : e);
}
export function saveEvents(id, events, chats) {
  const data = compact(events);
  if (write(EVENTS + id, data)) return;
  // Over quota: drop the transcripts of the oldest chats, then try once more.
  for (const old of [...chats].reverse()) {
    if (old.id === id) continue;
    try { localStorage.removeItem(EVENTS + old.id); } catch {}
    if (write(EVENTS + id, data)) return;
  }
}
export function removeChat(id) { try { localStorage.removeItem(EVENTS + id); } catch {} }

export const loadPref = (key, fallback = '') => { try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; } };
export const savePref = (key, value) => { try { value ? localStorage.setItem(key, value) : localStorage.removeItem(key); } catch {} };
export const loadSession = key => { try { return sessionStorage.getItem(key) || ''; } catch { return ''; } };
export const saveSession = (key, value) => { try { value ? sessionStorage.setItem(key, value) : sessionStorage.removeItem(key); } catch {} };
