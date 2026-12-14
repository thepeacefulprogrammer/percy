const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
globalThis.katex = require('../public/vendor/katex/katex.min.js');
const load = () => import('data:text/javascript;base64,' + Buffer.from(fs.readFileSync('public/js/message-format.js', 'utf8')).toString('base64'));

test('display TeX renders fractions and roots without paragraph wrapping', async () => {
  const { renderMarkdown } = await load();
  for (const source of [String.raw`\[E=\frac{mc^2}{\sqrt{1-v^2/c^2}}\]`, String.raw`$$E=\frac{mc^2}{\sqrt{1-v^2/c^2}}$$`]) {
    const html = renderMarkdown('Before\n' + source + '\nAfter');
    assert.match(html, /katex-display/);
    assert.match(html, /mfrac/);
    assert.match(html, /msqrt/);
    assert.doesNotMatch(html, /<p><span class="katex-display"/);
    assert.match(html, /<p>Before<\/p>/);
    assert.match(html, /<p>After<\/p>/);
  }
});

test('inline math is protected from emphasis and code stays literal', async () => {
  const { renderMarkdown } = await load();
  assert.match(renderMarkdown(String.raw`Use \(x_i^2\) and $y_j$.`), /katex/);
  assert.doesNotMatch(renderMarkdown(String.raw`Use \(x_i + y_j\).`), /<em>/);
  for (const source of [String.raw`\(x\)`, String.raw`\[x\]`, '$x$', '$$x$$']) {
    assert.doesNotMatch(renderMarkdown('`' + source + '`'), /katex/);
    assert.doesNotMatch(renderMarkdown('```tex\n' + source + '\n```'), /katex/);
  }
  assert.equal(renderMarkdown('Costs $5 and $10.'), '<p>Costs $5 and $10.</p>');
});

test('invalid and untrusted math cannot inject HTML', async () => {
  const { renderMarkdown } = await load();
  assert.doesNotThrow(() => renderMarkdown(String.raw`\[\unknowncommand{x}\]`));
  const html = renderMarkdown(String.raw`\(\href{javascript:alert(1)}{click}\)`);
  assert.doesNotMatch(html, /href="javascript:/);
  assert.doesNotMatch(renderMarkdown(String.raw`\(<script>alert(1)</script>\)`), /<script>/);
});
