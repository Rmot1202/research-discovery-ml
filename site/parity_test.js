// AI-use note: drafted with Perplexity Computer (an AI assistant) at the author's direction; reviewed by the author. See AI_USE_STATEMENT.md.
// node site/parity_test.js  -> checks the browser classifier against scikit-learn on 200 test papers
const fs = require("fs"), path = require("path");
const { load } = require("./classifier.js");
const M = JSON.parse(fs.readFileSync(path.join(__dirname, "data/model.json")));
const fx = JSON.parse(fs.readFileSync(path.join(__dirname, "parity.json")));
const clf = load(M); let same = 0, maxd = 0;
fx.forEach(f => { const r = clf.predict(f.text); if (r.ranked[0].code === f.pred) same++; maxd = Math.max(maxd, Math.abs(r.ranked[0].p - f.p)); });
console.log(`top-1 agreement with scikit-learn: ${same}/${fx.length}; max |p diff| ${maxd.toFixed(4)}`);
