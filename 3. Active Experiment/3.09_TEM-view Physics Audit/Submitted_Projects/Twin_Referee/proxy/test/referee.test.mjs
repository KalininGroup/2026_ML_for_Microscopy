// Tests for the page's number referee (docs/court/referee.js), run against the real record.
import { test } from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import vm from "node:vm";

const ctx = { window: {} };
vm.createContext(ctx);
for (const f of ["record.js", "referee.js"]) vm.runInContext(fs.readFileSync(new URL(`../../docs/court/${f}`, import.meta.url), "utf8"), ctx);
const { Referee: R, RECORD } = ctx.window;
const local = (x) => JSON.parse(JSON.stringify(x));   // arrays made inside the vm belong to another realm
const nums = (s) => local(R.numbers(s).map((n) => n.s));
const marks = (a) => local(R.check(a, RECORD).parts.filter((p) => p.type === "num").map((p) => `${p.s}:${p.where}`));

test("numbers are found in their usual spellings, and names are left alone", () => {
  assert.deepEqual(nums("x1.189, ×0.879, 3.6e-06, 3.6 × 10⁻⁶, 2.5x10^-3, 0.3–2.0"), ["1.189", "0.879", "3.6e-06", "3.6 × 10⁻⁶", "2.5x10^-3", "0.3", "2.0"]);
  assert.deepEqual(nums("SrTiO3, fix05, CC-37-mysteryA-1"), []);
  const [a, b] = R.numbers("3.6 × 10⁻⁶ and 0.968706");
  assert.equal(a.value, 3.6e-6);
  assert.equal(b.tol, 5e-7);
});

test("each number is checked against the entry its sentence cites, then the whole record", () => {
  assert.deepEqual(marks("The magnification is 0.968706 [C:magCal]."), ["0.968706:cited"]);
  assert.deepEqual(marks("The magnification is 0.9687 [C:magCal]."), ["0.9687:cited"]);
  assert.deepEqual(marks("The magnification is 0.9687 [C:Cc]."), ["0.9687:elsewhere"]);
  assert.deepEqual(marks("The magnification is 0.9731 [C:magCal]."), ["0.9731:missing"]);
  assert.deepEqual(marks("Cc and dE are 1.894 mm and 0.495 eV. [C:Cc][C:dE] Next."), ["1.894:cited", "0.495:cited"]);
  assert.deepEqual(marks("It is 0.9687. A new sentence follows [C:magCal]."), ["0.9687:elsewhere"]);
});

test("small counts are not checked, and made-up sources are caught", () => {
  const c = R.check("Of 14 laws, 7 break [T:summary][Z:invented].", RECORD);
  assert.equal(c.checked, 1);
  assert.equal(c.inCited, 1);
  assert.equal(c.cited, 2);
  assert.equal(c.unknown, 1);
});

test("the answer's text survives the split unchanged", () => {
  const a = "Focal spread 38.83 Å [C:focal_spread]; source 0.8624 Å [C:sourceSize, C:crossexam].\n\nDone.";
  const back = R.check(a, RECORD).parts.map((p) => (p.type === "cite" ? `[${p.ids.map((c) => c.id).join(", ")}]` : p.s)).join("");
  assert.equal(back, a);
});
