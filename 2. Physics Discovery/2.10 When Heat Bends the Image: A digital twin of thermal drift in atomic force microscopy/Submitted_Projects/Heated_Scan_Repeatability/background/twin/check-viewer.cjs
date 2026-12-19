// Optional pure script check. The minimal DOM below tests the actual inline handlers without a browser.
"use strict";
const fs = require("node:fs");
const vm = require("node:vm");
const assert = require("node:assert/strict");
const html = fs.readFileSync(__dirname + "/review.html", "utf8");
const data = html.split('<script id="payload" type="application/json">')[1].split("</script>")[0];
const js = html.split("<script>")[1].split("</script>")[0];
const elements = new Map([...html.matchAll(/\sid="([a-zA-Z]+)"/g)].map(match => [
  match[1], { options: [], add(opt) { this.options.push(opt); this.value ??= opt.value; },
              addEventListener(key, fn) { this[key] = fn; } }
]));
function get(id) { return elements.get(id); }
get("payload").textContent = data;
const document = { getElementById: get };
function Option(label,value) { return {label,value}; }
vm.runInNewContext(js,{document, Option},{timeout:3500});
assert.equal(get("explorer").hidden, false);
assert.equal(get("run").options.length, 2);
const all = JSON.parse(data);
for (const [i,d] of all.entries()) {
  get("run").value = i;
  get("run").change();
  for (const [r,c] of [[0,0],[d.rows>>1,d.cols>>1],[d.rows-1,d.cols-1]]) {
    get("row").value = r; get("row").input();
    get("col").value = c; get("col").input();
    assert(get("pixel").textContent.includes(d.t[r][c].toFixed(6)+" s"));
    assert(get("terms").textContent.includes("indicated "+d.scan[r][c].toFixed(3)+" nm"));
    for (const id of ["path","heights","effects"]) {
      const svg = get(id).innerHTML;
      assert(svg.includes("<polyline") && svg.includes("<circle"));
      assert(!/NaN|undefined|Infinity/.test(svg));
    }
  }
}
console.log("PASS offline viewer selectors, endpoints, central pixel and SVG coordinates in a DOM stub");
