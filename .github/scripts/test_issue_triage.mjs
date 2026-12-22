// Offline test for .github/workflows/issue-triage.yml: runs its labelling script with a mocked
// github/context and checks the labels it adds, and that every issue form has the field it reads.
// Keep this file identical in kornia-rs and kornia-slam.
// Usage: node .github/scripts/test_issue_triage.mjs [workflow.yml]
import fs from 'node:fs';

const at = (p) => new URL(`../${p}`, import.meta.url);
const lines = fs.readFileSync(process.argv[2] || at('workflows/issue-triage.yml'), 'utf8').split('\n');
const start = lines.findIndex(l => /^\s+script: \|\s*$/.test(l));
const indent = lines[start + 1].match(/^\s*/)[0].length;
const body = [];
for (const l of lines.slice(start + 1)) {
  if (l.trim() !== '' && l.match(/^\s*/)[0].length < indent) break;
  body.push(l.slice(indent));
}
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const run = new AsyncFunction('github', 'context', 'core', body.join('\n'));
const GATE = fs.readFileSync(at('workflows/issue-assignment.yml'), 'utf8');

// Returns the labels added, or the error.
async function open(text, { login = 'alice', assignees = [], gate = GATE } = {}) {
  let added = [];
  const github = { rest: {
    repos: { getContent: async () => ({ data: { content: Buffer.from(gate).toString('base64') } }) },
    issues: {
      get: async () => ({ data: { number: 7, user: { login }, assignees: assignees.map(a => ({ login: a })), body: text } }),
      addLabels: async ({ labels }) => { added = labels; },
    },
  } };
  try { await run(github, { repo: { owner: 'kornia', repo: 'x' }, issue: { number: 7 } }, {}); } catch (e) { return e.message; }
  return added.join(' ');
}

let bad = 0;
const check = (name, got, want) => {
  if (got !== want) bad++;
  console.log(got === want ? `PASS ${name}` : `FAIL ${name}  got '${got}', want '${want}'`);
};
const form = (risk) => `### Problem\n\nText.\n\n### Risk\n\n${risk}\n\n### Size\n\nS`;

check('no form: triage', await open('A bug.'), 'triage');
check('empty body: triage', await open(null), 'triage');
check('form says high: both labels', await open(form('high')), 'triage risk:high');
check('CRLF body, Risk last: both labels', await open('### Risk\r\n\r\nhigh\r\n'), 'triage risk:high');
for (const answer of ['low', 'not sure', '_No response_', 'high, I think', 'highest']) check(`form says '${answer}': triage only`, await open(form(answer)), 'triage');
check('"high" under another heading: triage only', await open('### Risk\n\nlow\n\n### Priority\n\nhigh'), 'triage');
check('"high" in prose: triage only', await open('The Risk is\n\nhigh'), 'triage');
check('core filer, not assigned yet: no triage', await open('A bug.', { login: 'Ducha-Aiki' }), '');
check('core filer, form says high: risk:high only', await open(form('high'), { login: 'edgarriba' }), 'risk:high');
check('already assigned: no triage', await open('A bug.', { assignees: ['bob'] }), '');
check('no CORE list: fails', await open('A bug.', { gate: 'const CORE = [];' }), 'no CORE list in issue-assignment.yml');

for (const f of fs.readdirSync(at('ISSUE_TEMPLATE/')).filter(f => f !== 'config.yml')) {
  const field = fs.readFileSync(at(`ISSUE_TEMPLATE/${f}`), 'utf8').split(/^  - type: /m).find(b => /^ {6}label: Risk$/m.test(b)) || '';
  check(`${f}: Risk options`, [...field.matchAll(/^ {8}- (.+)$/gm)].map(m => m[1]).join('|'), 'low|high|not sure');
}
console.log(bad ? `${bad} failed` : 'all passed');
process.exit(bad ? 1 : 0);
