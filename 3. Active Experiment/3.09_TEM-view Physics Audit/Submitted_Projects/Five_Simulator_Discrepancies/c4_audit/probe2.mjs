import * as P from "../TEM-view/js/physics.js";
const out={};
for (const [el,Z] of [["C",6],["O",8],["Si",14],["Ti",22],["Sr",38],["Au",79]]) out[el]=[0,0.1,0.2,0.3,0.5,0.8,1.2].map(s=>P.fElec(Z,s)/Math.exp(-0.4*s*s)); // strip the DW factor
console.log(JSON.stringify(out));
