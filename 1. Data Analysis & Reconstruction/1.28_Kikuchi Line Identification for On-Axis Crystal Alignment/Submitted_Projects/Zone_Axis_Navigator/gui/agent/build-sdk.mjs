// Bundle the Anthropic TypeScript SDK into one browser script: ../vendor/anthropic-sdk.js
// build.py inlines it into the page, so the page stays a single file.
//   cd gui/agent && npm install && npm run build
import { build } from 'esbuild';
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const here = fileURLToPath(new URL('.', import.meta.url));
const out = fileURLToPath(new URL('../vendor/anthropic-sdk.js', import.meta.url));
const version = JSON.parse(readFileSync(new URL('./node_modules/@anthropic-ai/sdk/package.json', import.meta.url))).version;
await build({
  stdin: { contents: "import Anthropic from '@anthropic-ai/sdk'; globalThis.Anthropic = Anthropic;", resolveDir: here, loader: 'js' },
  bundle: true, format: 'iife', platform: 'browser', target: 'es2020', minify: true, legalComments: 'none', outfile: out,
});
const js = `/* @anthropic-ai/sdk ${version}, MIT licence, https://github.com/anthropics/anthropic-sdk-typescript */\n` + readFileSync(out, 'utf8').replace(/<\/script/gi, '<\\/script');
writeFileSync(out, js);
console.log(`wrote vendor/anthropic-sdk.js (${(js.length / 1024).toFixed(0)} kB, SDK ${version})`);
