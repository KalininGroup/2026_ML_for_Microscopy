// Thickness of gold along the beam (A) in TEM-view's own atom list, on a map around the centre of the field. node gold_column.mjs TEMVIEW_FOLDER
const P = await import(process.argv[2] + '/js/physics.js'); const s = P.SPECIMENS.au, A = s.atoms, R = [];
for (let i = 0; i < A.x.length; i++) R.push([A.ox + A.x[i] - s.center[0], A.oy + A.y[i] - s.center[1], A.L[i]]);
console.log(JSON.stringify(R));
