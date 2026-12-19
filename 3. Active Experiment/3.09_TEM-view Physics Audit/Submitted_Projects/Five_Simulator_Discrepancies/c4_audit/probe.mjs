import * as P from "../TEM-view/js/physics.js";
const c=P.CRYST;
for (const [k,hkl] of [["au",[1,1,1]],["au",[2,0,0]],["au",[2,2,0]],["si",[1,1,1]],["si",[2,2,0]],["si",[4,0,0]],["sto",[1,0,0]],["sto",[1,1,0]]]) {
  const cr=c[k]; const F=P.structF(cr,...hkl);
  const s=Math.hypot(...hkl)/(2*cr.a);
  console.log(k,hkl.join(""),"s",s.toFixed(3),"F",F.toFixed(2),"xi100",(P.extinction(cr,F,100)/10).toFixed(1),"xi200",(P.extinction(cr,F,200)/10).toFixed(1),"nm; pi-version200",(Math.PI*cr.Vc/(P.wavelength(200)*P.gammaOf(200)*F)/10).toFixed(1));
}
console.log("fElec Au s=0",P.fElec(79,0).toFixed(2),"Si",P.fElec(14,0).toFixed(2),"C",P.fElec(6,0).toFixed(2),"Au s=0.5",P.fElec(79,0.5).toFixed(2),"Si s=0.5",P.fElec(14,0.5).toFixed(2));
