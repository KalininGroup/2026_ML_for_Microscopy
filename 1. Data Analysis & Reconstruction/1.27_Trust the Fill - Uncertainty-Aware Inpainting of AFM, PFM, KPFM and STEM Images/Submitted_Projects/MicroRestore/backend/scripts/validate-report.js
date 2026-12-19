// Informe de validación: node scripts/validate-report.js [dir]
import { readFileSync, writeFileSync } from 'node:fs';
import { table, riskCoverage, distanceCoverage, summarize } from '../validation/aggregate.js';
import { TYPES } from '../validation/protocol.js';

const dir = process.argv[2] ?? 'outputs/validation';
const { methods, records } = JSON.parse(readFileSync(`${dir}/records.json`, 'utf8'));
const modalities = [...new Set(records.map(r => r.modality))];
const f = (s, d = 3) => (s ? `${s.value.toFixed(d)} [${s.lo.toFixed(d)}, ${s.hi.toFixed(d)}]` : '—');

const out = [];
const log = (...a) => { const t = a.join(' '); out.push(t); console.log(t); };

log(`# Validación (${records.length} ejecuciones, ${new Set(records.map(r => r.id)).size} imágenes)\n`);
log('## NRMSE global por método (IC 95 % por imagen)\n');
for (const m of methods) log(`- ${m}: ${f(table(records, m, ['all'], () => 'all').all.nrmse)}`);

for (const [title, keys, key] of [['modalidad', modalities, r => r.modality], ['máscara', TYPES, r => r.type]]) {
  log(`\n## NRMSE por ${title}\n`);
  log('| ' + title + ' | ' + methods.join(' | ') + ' |');
  log('|---|' + methods.map(() => '---').join('|') + '|');
  const tabs = Object.fromEntries(methods.map(m => [m, table(records, m, keys, key)]));
  for (const k of keys) log(`| ${k} | ` + methods.map(m => f(tabs[m][k].nrmse)).join(' | ') + ' |');
}

for (const m of methods.filter(m => records.some(r => r.methods[m]?.coverage))) {
  log(`\n## ${m}: incertidumbre\n`);
  for (const [title, keys, key] of [['modalidad', modalities, r => r.modality], ['máscara', TYPES, r => r.type], ['global', ['all'], () => 'all']]) {
    const t = table(records, m, keys, key);
    log(`\n| ${title} | corr σ–error | CRPS | calib | cov50 | cov80 | cov90 | cov95 | sharpness |`);
    log('|---|---|---|---|---|---|---|---|---|');
    for (const k of keys) {
      const x = t[k];
      log(`| ${k} | ${f(x.unc_err_corr)} | ${f(x.crps, 4)} | ${f(x.calib_error)} | ${f(x.cov50, 2)} | ${f(x.cov80, 2)} | ${f(x.cov90, 2)} | ${f(x.cov95, 2)} | ${f(x.sharpness, 4)} |`);
    }
  }
  log('\nRiesgo-cobertura (NRMSE al conservar la fracción de menor σ):');
  log(riskCoverage(records, m).map(p => `${p.coverage.toFixed(1)}→${p.nrmse.toFixed(4)}`).join('  '));
}
if (records.some(r => r.dist90)) {
  log('\n## Cobertura 90 % según la distancia al dato observado (structured)\n');
  for (const b of distanceCoverage(records)) log(`- ${b.from}–${b.to ?? '∞'} px: ${b.coverage90?.toFixed(3)} (${b.pixels} píxeles)`);
}
if (records.some(r => Object.values(r.methods).some(x => x.physics))) {
  log('\n## Métricas físicas en la región oculta (1 = igual que la referencia)\n');
  log('| método | modalidad | gradiente | rugosidad | bordes | picos Fourier (recuperados) | intensidad de picos |');
  log('|---|---|---|---|---|---|---|');
  for (const m of methods.filter(m => records.some(r => r.methods[m]?.physics))) {
    for (const mod of modalities) {
      const rows = records.filter(r => r.modality === mod && r.methods[m]?.physics);
      const g = k => summarize(rows, r => r.methods[m].physics[k]);
      log(`| ${m} | ${mod} | ${f(g('gradient_ratio'), 2)} | ${f(g('roughness_ratio'), 2)} | ${f(g('edge_preservation'), 2)} | ${mod === 'haadf_stem' ? f(g('fourier_peak_recovery'), 2) : '—'} | ${mod === 'haadf_stem' ? f(g('fourier_peak_intensity'), 2) : '—'} |`);
    }
  }
}
writeFileSync(`${dir}/report.md`, out.join('\n') + '\n');
