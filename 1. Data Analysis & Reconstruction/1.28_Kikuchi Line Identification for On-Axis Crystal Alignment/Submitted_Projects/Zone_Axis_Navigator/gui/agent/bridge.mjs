// Local bridge for the Claude agent of the Zone Axis Navigator.
//
//   cd gui/agent && npm install && node bridge.mjs        then open http://127.0.0.1:8787
//
// It serves the studio page and passes the page's requests to the Claude API with the
// credentials of this computer: a sign-in made with `ant auth login`, or ANTHROPIC_API_KEY.
// The browser never sees a key. It listens on 127.0.0.1 only and refuses requests from
// other web pages (Origin and Host are checked), so other sites cannot spend your credits.
import Anthropic from '@anthropic-ai/sdk';
import { createServer } from 'node:http';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { Readable } from 'node:stream';

const PORT = +(process.argv.find(a => /^--port=\d+$/.test(a))?.slice(7) || process.env.KIKUCHI_BRIDGE_PORT || 8787);
const PAGE = fileURLToPath(new URL('../../Kikuchi_alignment_studio.html', import.meta.url));
const HOSTS = new Set([`127.0.0.1:${PORT}`, `localhost:${PORT}`]);
let client; // made on first use, so the bridge starts even before you sign in
const api = () => (client ??= new Anthropic({ maxRetries: 0 })); // the page's SDK retries; avoid doing it twice

const send = (res, status, body, type = 'application/json') => {
  res.writeHead(status, { 'content-type': type, 'cache-control': 'no-store', 'x-content-type-options': 'nosniff' });
  res.end(typeof body === 'string' || Buffer.isBuffer(body) ? body : JSON.stringify(body));
};
const apiError = (res, status, type, message) => send(res, status, { type: 'error', error: { type, message } });
const readBody = req => new Promise((ok, bad) => {
  const parts = []; let n = 0;
  req.on('data', c => { n += c.length; if (n > 20e6) { bad(new Error('request too large')); req.destroy(); } else parts.push(c); });
  req.on('end', () => ok(Buffer.concat(parts).toString('utf8'))); req.on('error', bad);
});

const server = createServer(async (req, res) => {
  const origin = req.headers.origin;
  if (!HOSTS.has(req.headers.host) || (origin && !HOSTS.has(origin.replace(/^http:\/\//, ''))))
    return apiError(res, 403, 'permission_error', 'The bridge only answers the studio page it serves.');
  const path = req.url.split('?')[0];
  try {
    if (req.method === 'GET' && (path === '/' || path === '/index.html'))
      return send(res, 200, readFileSync(PAGE), 'text/html; charset=utf-8');
    if (req.method === 'GET' && path === '/favicon.ico') { res.writeHead(204); return res.end(); }
    if (req.method === 'GET' && path === '/bridge') return send(res, 200, { bridge: true, });
    if (req.method === 'POST' && path === '/v1/messages') {
      const body = JSON.parse(await readBody(req));
      const betas = String(req.headers['anthropic-beta'] || '').split(',').map(s => s.trim()).filter(Boolean);
      if (betas.length) body.betas = betas;
      const ac = new AbortController();
      res.on('close', () => { if (!res.writableFinished) ac.abort(); }); // the page pressed Stop
      const up = await api().beta.messages.create(body, { signal: ac.signal }).asResponse();
      const headers = { 'cache-control': 'no-store' };
      for (const k of ['content-type', 'request-id', 'anthropic-ratelimit-requests-remaining']) if (up.headers.get(k)) headers[k] = up.headers.get(k);
      res.writeHead(up.status, headers);
      return Readable.fromWeb(up.body).pipe(res);
    }
    return apiError(res, 404, 'not_found_error', 'Not found.');
  } catch (err) {
    if (err instanceof Anthropic.APIError && err.status) {
      const e = err.error && err.error.error ? err.error.error : { type: 'api_error', message: err.message };
      return apiError(res, err.status, e.type, e.message);
    }
    if (err instanceof Anthropic.APIUserAbortError) return res.destroy();
    const noCreds = /api key|apiKey|authToken|credential/i.test(err.message);
    return apiError(res, noCreds ? 401 : 502, noCreds ? 'authentication_error' : 'api_error',
      noCreds ? 'The bridge has no Claude credentials. Run `ant auth login`, or set ANTHROPIC_API_KEY, then restart the bridge.' : 'Bridge: ' + err.message);
  }
});

server.listen(PORT, '127.0.0.1', () => {
  console.log(`Zone Axis Navigator: http://127.0.0.1:${PORT}`);
  console.log('Claude requests use this computer\'s sign-in (ant auth login) or ANTHROPIC_API_KEY. Ctrl+C stops the bridge.');
});
