export async function request(path, options) {
  const response = await fetch(path, { cache: 'no-store', ...options });
  if (!response.ok) {
    if (response.status === 401) throw Error('Access expired. Reopen the session link.');
    const detail = await response.json().catch(() => ({}));
    throw Error(typeof detail.detail === 'string' ? detail.detail : detail.error || `Request failed (HTTP ${response.status}).`);
  }
  return response;
}

export function post(json, signal) {
  return { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(json), signal };
}

// Events may span several network reads, including the two bytes of a CRLF.
export async function readEvents(response, onEvent) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = '';
  let done = false;
  try {
    while (true) {
      const part = await reader.read();
      buffer += part.value || '';
      let delimiter;
      while ((delimiter = /\r?\n\r?\n/.exec(buffer))) {
        const block = buffer.slice(0, delimiter.index);
        buffer = buffer.slice(delimiter.index + delimiter[0].length);
        const data = block.split(/\r?\n/).filter(line => line.startsWith('data:'))
          .map(line => line.slice(5).replace(/^ /, '')).join('\n');
        if (data) {
          const event = JSON.parse(data);
          onEvent(event);
          if (event.type === 'done') done = true;
        }
      }
      if (part.done) break;
    }
    if (!done) throw Error('The answer stream closed before completion.');
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function formatSource(source) {
  return { cuad: 'CUAD', contractnli: 'ContractNLI', maud: 'MAUD', privacy_qa: 'PrivacyQA' }[source] || source;
}
