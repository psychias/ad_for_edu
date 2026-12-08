// Run by tests/scorer_parity.py: compare the page's scorer with the Python scores in the fixtures.
const fs = require("fs");
const path = require("path");
const scorer = require(path.join(__dirname, "..", "assets", "js", "scorer.js"));

const cases = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const names = ["style", "terminology", "length", "deixis"];
let failures = 0;

cases.forEach((c, i) => {
  const result = scorer.score(c.text, c);
  for (const name of names) {
    const got = result.parts[name] === null ? null : result.parts[name].score;
    const want = c.expected[name];
    const same = got === null || want === null ? got === want : Math.abs(got - want) < 1e-9;
    if (!same) {
      failures += 1;
      if (failures <= 15) console.log(`case ${i} ${name}: python ${want}, javascript ${got}\n   ${JSON.stringify(c.text).slice(0, 160)}`);
    }
  }
  // The overall score is the mean of the categories that apply, as in compliance/scorer.py.
  const applied = names.map((n) => c.expected[n]).filter((v) => v !== null);
  const mean = applied.reduce((a, b) => a + b, 0) / applied.length;
  if (Math.abs(result.overall - mean) > 1e-9) { failures += 1; console.log(`case ${i} overall: ${mean} vs ${result.overall}`); }
});

console.log(`${cases.length} descriptions, ${names.length} categories each: ${failures} difference(s)`);
process.exit(failures ? 1 : 0);
