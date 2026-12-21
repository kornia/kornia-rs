// Offline test for .github/workflows/issue-assignment.yml: runs its script: block
// with a mocked github/context/core and checks the API writes of each case.
// Usage: node .github/scripts/test_issue_assignment.mjs [workflow.yml]
// Keep this file identical in kornia-rs and kornia-slam.
import fs from 'node:fs';

const path = process.argv[2] || new URL('../workflows/issue-assignment.yml', import.meta.url);
const lines = fs.readFileSync(path, 'utf8').split('\n');
const start = lines.findIndex(l => /^\s+script: \|\s*$/.test(l));
const indent = lines[start + 1].match(/^\s*/)[0].length;
const body = [];
for (const l of lines.slice(start + 1)) {
  if (l.trim() !== '' && l.match(/^\s*/)[0].length < indent) break;
  body.push(l.slice(indent));
}
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const run = new AsyncFunction('github', 'context', 'core', body.join('\n'));

const OWNER = 'kornia', REPO = 'kornia-rs', BOT = 'github-actions[bot]', ME = 'edgarriba';
const CORE = ['edgarriba', 'ducha-aiki', 'cjpurackal'];
const err = (status) => Object.assign(new Error(`HTTP ${status}`), { status });
const LINE = (who) => `**Reserved for maintainer** (${who.map(l => '@' + l).join(', ')}): not open for outside PRs. <!-- reserved -->\n\n`;

function world() {
  return { prs: {}, issues: {}, events: {}, issueEvents: {}, comments: {}, timeline: {}, writes: [], notices: [], fail: {} };
}
// Issues and pull requests share one number space: tests keep their numbers apart.
function addPr(w, n, login, body, extra = {}) {
  w.prs[n] = { number: n, user: { login, type: extra.type || 'User' }, body, state: 'open', merged: false, ...extra };
  w.events[n] = w.events[n] || [];
  w.comments[n] = w.comments[n] || [];
}
// An issue in the state the workflow keeps: labels and reserved line follow the assignees.
function addIssue(w, key, assignees = [], extra = {}) {
  const n = Number(key.split('#')[1]);
  const core = assignees.length > 0 && assignees.every(a => CORE.includes(a.toLowerCase()));
  w.issues[key] = {
    number: n, state: 'open', assignees: assignees.map(login => ({ login })),
    labels: assignees.length ? ['status:in-progress'] : ['status:ready'],
    body: (core ? LINE(assignees) : '') + 'Issue text.', ...extra,
  };
  w.issueEvents[key] = assignees.map(login => ({ event: 'assigned', actor: { login: extra.assigner || ME }, assignee: { login }, assigner: { login: extra.assigner || ME } }));
}
const issueKey = (owner, repo, n) => `${owner}/${repo}#${n}`;

function mock(w) {
  let cid = 100 + Object.values(w.comments).flat().length;
  const rest = {
    pulls: {
      get: async ({ pull_number }) => ({ data: structuredClone(w.prs[pull_number]) }),
      list: async ({ state }) => ({ data: Object.values(w.prs).filter(p => p.state === state).map(p => structuredClone(p)) }),
      update: async ({ pull_number, state }) => {
        if (state === 'open' && w.fail.reopen) throw err(w.fail.reopen);
        w.writes.push(`pulls.update #${pull_number} ${state}`);
        w.prs[pull_number].state = state;
        w.events[pull_number].push({ event: state === 'closed' ? 'closed' : 'reopened', actor: { login: BOT } });
        return { data: {} };
      },
    },
    issues: {
      get: async ({ owner, repo, issue_number }) => {
        if (w.fail.issuesGet) throw err(w.fail.issuesGet);
        if (w.onIssueGet) w.onIssueGet(owner, repo, issue_number);
        const i = w.issues[issueKey(owner, repo, issue_number)];
        if (!i) throw err(404);
        return { data: structuredClone(i) };
      },
      listEvents: async ({ owner, repo, issue_number }) => ({ data: w.issueEvents[issueKey(owner, repo, issue_number)] || w.events[issue_number] || [] }),
      listComments: async ({ issue_number }) => ({ data: w.comments[issue_number] || [] }),
      listEventsForTimeline: async ({ issue_number }) => ({ data: w.timeline[issue_number] || [] }),
      listForRepo: async ({ state, assignee }) => ({ data: [
        ...Object.entries(w.issues).filter(([k, i]) => k.startsWith(`${OWNER}/${REPO}#`) && i.state === state).map(([, i]) => structuredClone(i)),
        ...Object.values(w.prs).filter(p => p.state === state).map(p => ({ number: p.number, pull_request: {}, assignees: [] })),
      ].filter(i => !assignee || i.assignees.some(a => a.login === assignee)) }),
      createComment: async ({ issue_number, body }) => {
        w.writes.push(`createComment #${issue_number}`);
        const c = { id: cid++, user: { login: BOT }, body };
        (w.comments[issue_number] = w.comments[issue_number] || []).push(c);
        return { data: structuredClone(c) };
      },
      updateComment: async ({ comment_id, body }) => {
        w.writes.push(`updateComment ${comment_id}`);
        for (const cs of Object.values(w.comments)) for (const c of cs) if (c.id === comment_id) c.body = body;
        return { data: {} };
      },
      addAssignees: async ({ issue_number, assignees }) => {
        w.writes.push(`addAssignees #${issue_number} ${assignees.join(',')}`);
        w.issues[issueKey(OWNER, REPO, issue_number)].assignees.push(...assignees.map(login => ({ login })));
        return { data: {} };
      },
      addLabels: async ({ issue_number, labels }) => {
        w.writes.push(`addLabels #${issue_number} ${labels.join(',')}`);
        w.issues[issueKey(OWNER, REPO, issue_number)].labels.push(...labels);
        return { data: {} };
      },
      removeLabel: async ({ issue_number, name }) => {
        const i = w.issues[issueKey(OWNER, REPO, issue_number)];
        if (!i.labels.includes(name)) throw err(404);
        w.writes.push(`removeLabel #${issue_number} ${name}`);
        i.labels = i.labels.filter(l => l !== name);
        return { data: {} };
      },
      update: async ({ issue_number, body }) => {
        w.writes.push(`update #${issue_number} body`);
        w.issues[issueKey(OWNER, REPO, issue_number)].body = body;
        return { data: {} };
      },
    },
  };
  return { github: { rest, paginate: async (fn, params) => (await fn(params)).data }, core: {
    notice: (m) => w.notices.push(m),
    info: (m) => w.notices.push(m),
    summary: { addRaw(t) { w.summary = (w.summary || '') + t; return this; }, async write() { return this; } },
  } };
}

async function fire(w, eventName, payload) {
  const { github, core } = mock(w);
  try { await run(github, { eventName, payload, repo: { owner: OWNER, repo: REPO } }, core); return null; } catch (e) { return e; }
}
const prEvent = (w, action, n, sender) => fire(w, 'pull_request_target', { action, pull_request: { number: n }, sender: { login: sender || w.prs[n].user.login } });
const xref = (w, issue, prs) => { w.timeline[issue] = prs.map(n => ({ event: 'cross-referenced', source: { issue: { number: n, html_url: `https://github.com/${OWNER}/${REPO}/pull/${n}`, user: { login: w.prs[n].user.login } } } })); };
const assign = (w, issue, who, by = ME) => {
  const key = issueKey(OWNER, REPO, issue);
  w.issues[key].assignees.push({ login: who });
  (w.issueEvents[key] = w.issueEvents[key] || []).push({ event: 'assigned', actor: { login: by }, assignee: { login: who }, assigner: { login: by } });
  return fire(w, 'issues', { action: 'assigned', issue: { number: issue }, assignee: { login: who }, sender: { login: by } });
};
const unassign = (w, issue, who, by = ME) => {
  const i = w.issues[issueKey(OWNER, REPO, issue)];
  i.assignees = i.assignees.filter(a => a.login !== who);
  return fire(w, 'issues', { action: 'unassigned', issue: { number: issue }, assignee: { login: who }, sender: { login: by } });
};
const gate = (w, n) => w.comments[n].filter(c => c.user.login === BOT && c.body.includes('<!-- assignment-gate -->'));
const issue = (w, n, repo = REPO) => w.issues[issueKey(OWNER, repo, n)];

const results = [];
const check = (name, ok, detail) => results.push({ name, ok: Boolean(ok), detail });
const W = (w) => JSON.stringify(w.writes);

// Pull requests by outside contributors
{ const w = world(); addPr(w, 1, 'alice', 'Adds a thing.');
  const e = await prEvent(w, 'opened', 1);
  check('no link: comment + close', !e && W(w) === '["createComment #1","pulls.update #1 closed"]' && gate(w, 1)[0].body.includes('it links no issue'), W(w));
  check('close comment says not to open a new pull request', gate(w, 1)[0].body.includes('Do not open a new pull request for this; it is closed the same way.'), gate(w, 1)[0].body); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 2, 'alice', 'Closes #5');
  await prEvent(w, 'opened', 2);
  check('unassigned issue: comment + close', W(w) === '["createComment #2","pulls.update #2 closed"]' && gate(w, 2)[0].body.includes('#5 is not assigned to @alice'), W(w));
  w.writes = []; await prEvent(w, 'edited', 2);
  check('edited, same reason: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5', ['alice']); addPr(w, 3, 'alice', 'Fixes #5');
  await prEvent(w, 'opened', 3);
  check('assigned by a core maintainer: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5', ['alice'], { assigner: 'alice' }); addPr(w, 4, 'alice', 'Fixes #5');
  await prEvent(w, 'opened', 4);
  check('maintain-role self-assignment: closed', w.prs[4].state === 'closed' && gate(w, 4)[0].body.includes('#5 was not assigned to @alice by a core maintainer'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 55, 'alice', 'Resolves #5');
  await prEvent(w, 'opened', 55); w.writes = []; xref(w, 5, [55]);
  const e = await assign(w, 5, 'alice');
  check('issue assigned: reopened, mirror set, 1 comment', !e && w.prs[55].state === 'open' && W(w) === '["removeLabel #5 status:ready","addLabels #5 status:in-progress","pulls.update #55 open","updateComment 100"]' && gate(w, 55).length === 1 && gate(w, 55)[0].body.includes('Reopened'), W(w));
  w.writes = []; const e2 = await assign(w, 5, 'bob');
  check('second assignee: 0 writes', !e2 && W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 51, 'alice', 'Resolves #5');
  await prEvent(w, 'opened', 51); w.writes = []; xref(w, 5, [51]);
  await assign(w, 5, 'alice', 'alice');
  check('self-assigned by a non-core user: stays closed', w.prs[51].state === 'closed' && gate(w, 51)[0].body.includes('by a core maintainer'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5', ['alice']); addIssue(w, 'kornia/kornia-rs#6'); addPr(w, 66, 'alice', 'Closes #5\nCloses #6');
  await prEvent(w, 'opened', 66);
  check('one of two closing links unassigned: closed', w.prs[66].state === 'closed' && gate(w, 66)[0].body.includes('#6 is not assigned') && !gate(w, 66)[0].body.includes('#5 '), W(w)); }

// Exemptions
{ const w = world(); addPr(w, 71, 'dependabot[bot]', '', { type: 'Bot' }); addPr(w, 72, 'EdgarRiba', ''); addPr(w, 73, 'ducha-aiki', ''); addPr(w, 74, 'cjpurackal', '');
  for (const n of [71, 72, 73, 74]) await prEvent(w, 'opened', n);
  check('dependabot and core authors: 0 writes', W(w) === '[]', W(w));
  addPr(w, 75, 'someWriter', ''); addPr(w, 76, 'renovate[bot]', '', { type: 'Bot' });
  await prEvent(w, 'opened', 75); await prEvent(w, 'opened', 76);
  check('non-core writer gated', w.prs[75].state === 'closed', W(w));
  check('unlisted App bot gated', w.prs[76].state === 'closed', W(w)); }

// Dispatch sweep
for (const live of [false, true]) {
  const w = world(); addIssue(w, 'kornia/kornia-rs#5', ['alice']); addIssue(w, 'kornia/kornia-rs#9', ['ducha-aiki'], { body: 'Plain.', labels: ['triage'] });
  addPr(w, 81, 'alice', 'Closes #5'); addPr(w, 82, 'bob', 'no link'); addPr(w, 83, 'carol', 'Closes #5'); addPr(w, 84, 'edgarriba', ''); addPr(w, 85, 'dave', 'old', { state: 'closed' });
  const e = await fire(w, 'workflow_dispatch', { inputs: { dry_run: live ? 'false' : 'true' }, sender: { login: ME } });
  if (!live) check('dispatch dry run: summary lists #N author reason and counts', (w.summary || '').includes('- #82 @bob it links no issue') && w.summary.includes('- #83 @carol #5 is not assigned to @carol') && w.summary.includes('Would close 2 pull requests') && w.summary.includes('Would reserve 1 and unreserve 0 issues, relabel 1 issues'), w.summary);
  if (!live) check('dispatch dry run: 0 writes; logs closes, relabel and reserve', !e && W(w) === '[]' && w.notices.some(n => n.startsWith('#82 would close')) && w.notices.some(n => n.startsWith('#83 would close')) && !w.notices.some(n => /#8[145] /.test(n)) && w.notices.includes('dry run: would reserve #9') && w.notices.includes('dry run: would remove triage from #9'), W(w) + ' ' + JSON.stringify(w.notices));
  else check('dispatch live: mirrors #9, closes #82 #83 only', !e && W(w) === '["removeLabel #9 triage","addLabels #9 status:in-progress","update #9 body","createComment #82","pulls.update #82 closed","createComment #83","pulls.update #83 closed"]' && issue(w, 9).body === LINE(['ducha-aiki']) + 'Plain.', W(w));
  if (live) {
    const c = gate(w, 82)[0].body;
    check('sweep close comment: one-time cleanup wording', c.includes('<!-- closed-by-sweep -->') && c.includes('one-time cleanup') && c.includes('reopens by itself once a core maintainer assigns the issue to you') && !c.includes('Do not open a new pull request'), c);
    w.writes = []; await prEvent(w, 'edited', 82);
    check('swept PR edited, same reason: sweep text kept, 0 writes', W(w) === '[]' && gate(w, 82)[0].body === c, W(w));
  }
}
{ const w = world(); addPr(w, 86, 'bob', 'no link');
  await fire(w, 'workflow_dispatch', { inputs: {}, sender: { login: ME } });
  check('dispatch without input: dry run', W(w) === '[]', W(w)); }

// Who closed or reopened
{ const w = world(); addPr(w, 9, 'alice', 'no link', { state: 'closed' }); w.events[9].push({ event: 'closed', actor: { login: 'alice' } });
  await prEvent(w, 'edited', 9);
  check('closed by author then edited: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addPr(w, 10, 'alice', 'no link'); await prEvent(w, 'opened', 10);
  w.prs[10].state = 'open'; w.events[10].push({ event: 'reopened', actor: { login: 'Ducha-Aiki' } }); w.writes = [];
  await prEvent(w, 'reopened', 10, 'Ducha-Aiki'); await prEvent(w, 'edited', 10);
  check('core reopen then edit: 0 writes', W(w) === '[]', W(w));
  const v = world(); addPr(v, 101, 'alice', 'no link'); await prEvent(v, 'opened', 101);
  v.prs[101].state = 'open'; v.events[101].push({ event: 'reopened', actor: { login: 'someWriter' } }); v.writes = [];
  await prEvent(v, 'reopened', 101, 'someWriter');
  check('non-core reopen: closed again', v.prs[101].state === 'closed' && W(v) === '["pulls.update #101 closed"]', W(v)); }

// Link forms
{ const w = world(); addIssue(w, 'kornia/kornia-rs#7', ['alice']); addPr(w, 11, 'alice', 'Closes kornia/kornia-rs#7');
  await prEvent(w, 'opened', 11);
  check('Closes kornia/kornia-rs#7 assigned: pass', W(w) === '[]', W(w));
  const v = world(); addIssue(v, 'kornia/kornia-slam#3', ['alice']); addPr(v, 111, 'alice', 'Part of https://github.com/kornia/kornia-slam/issues/3');
  await prEvent(v, 'opened', 111);
  check('Part of a kornia-slam issue URL, assigned: pass', W(v) === '[]', W(v));
  const u = world(); addPr(u, 112, 'alice', 'Fixes other/org#1');
  await prEvent(u, 'opened', 112);
  check('only Fixes other/org#1: links no issue', u.prs[112].state === 'closed' && gate(u, 112)[0].body.includes('it links no issue'), W(u)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5', ['alice']); addPr(w, 20, 'alice', 'Fixes [#5](https://github.com/kornia/kornia-rs/issues/5)');
  await prEvent(w, 'opened', 20);
  check('Fixes [#5](url) assigned: pass', W(w) === '[]', W(w));
  for (const [i, b] of ['Refs #5', 'Relates to #5', 'See #5', 'prefixes #5', '<!-- Fixes #5 -->'].entries()) {
    const v = world(); addIssue(v, 'kornia/kornia-rs#5', ['alice']); addPr(v, 201 + i, 'alice', b);
    await prEvent(v, 'opened', 201 + i);
    check(`'${b}': links no issue`, gate(v, 201 + i)[0]?.body.includes('it links no issue'), W(v));
  } }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#1521', ['alice']); addIssue(w, 'kornia/kornia-rs#1365'); addPr(w, 1599, 'alice', 'Closes #1521. Part of #1365');
  await prEvent(w, 'opened', 1599);
  check('Closes assigned + Part of unassigned epic: pass', W(w) === '[]', W(w));
  const v = world(); addIssue(v, 'kornia/kornia-rs#1365'); addPr(v, 1600, 'alice', 'Part of #1365');
  await prEvent(v, 'opened', 1600);
  check('only Part of an unassigned issue: closed', v.prs[1600].state === 'closed' && gate(v, 1600)[0].body.includes('#1365 is not assigned'), W(v));
  const u = world(); addIssue(u, 'kornia/kornia-rs#1365', ['alice']); addPr(u, 1601, 'alice', 'Part of #1365');
  await prEvent(u, 'opened', 1601);
  check('only Part of an assigned issue: pass', W(u) === '[]', W(u));
  const t = world(); addIssue(t, 'kornia/kornia-rs#1521'); addIssue(t, 'kornia/kornia-rs#1365', ['alice']); addPr(t, 1602, 'alice', 'Closes #1521. Part of #1365');
  await prEvent(t, 'opened', 1602);
  check('Closes unassigned + Part of assigned: closed on the closing link', t.prs[1602].state === 'closed' && gate(t, 1602)[0].body.includes('#1521 is not assigned') && !gate(t, 1602)[0].body.includes('#1365'), W(t)); }

// Failures
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 12, 'alice', 'Closes #5'); w.fail.issuesGet = 500;
  const e = await prEvent(w, 'opened', 12);
  check('issues.get 500: job fails, 0 writes', e && e.status === 500 && W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#19', ['alice'], { pull_request: {} }); addPr(w, 13, 'alice', 'Closes #19');
  await prEvent(w, 'opened', 13);
  check('link is a pull request: closed', w.prs[13].state === 'closed' && gate(w, 13)[0].body.includes('#19 is a pull request'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 14, 'alice', 'Closes #5');
  await prEvent(w, 'opened', 14); w.writes = []; w.fail.reopen = 422; xref(w, 5, [14]);
  const e = await assign(w, 5, 'alice');
  check('reopen 422: open-a-new-PR comment', !e && w.prs[14].state === 'closed' && gate(w, 14).length === 1 && gate(w, 14)[0].body.includes('Open a new pull request'), W(w)); }
{ const w = world(); addPr(w, 16, 'alice', 'no link', { state: 'closed', merged: true });
  await prEvent(w, 'edited', 16);
  check('merged: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#5'); addPr(w, 21, 'alice', 'Closes #5');
  let reads = 0; w.onIssueGet = () => { if (++reads === 2) w.issues['kornia/kornia-rs#5'].assignees.push({ login: 'alice' }); w.issueEvents['kornia/kornia-rs#5'] = [{ event: 'assigned', assignee: { login: 'alice' }, assigner: { login: ME } }]; };
  await prEvent(w, 'opened', 21);
  check('assigned during the close: reopened, 1 comment', w.prs[21].state === 'open' && gate(w, 21).length === 1 && gate(w, 21)[0].body.includes('Reopened'), W(w)); }

// Core maintainers' own pull requests
{ const w = world(); addIssue(w, 'kornia/kornia-rs#30'); addIssue(w, 'kornia/kornia-slam#31'); addPr(w, 17, 'EdgarRiba', 'Closes #30\nCloses kornia/kornia-slam#31');
  await prEvent(w, 'opened', 17);
  check('core PR, unassigned issue: assignment, labels and reserved line in one run', W(w) === '["addAssignees #30 EdgarRiba","removeLabel #30 status:ready","addLabels #30 status:in-progress","update #30 body"]' && issue(w, 30).body === LINE(['EdgarRiba']) + 'Issue text.' && w.prs[17].state === 'open' && w.comments[17].length === 0 && issue(w, 31, 'kornia-slam').assignees.length === 0, W(w));
  w.writes = []; await prEvent(w, 'edited', 17);
  check('core PR edited again: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#32', ['alice']); addPr(w, 18, 'ducha-aiki', 'Fixes #32');
  await prEvent(w, 'opened', 18);
  check('core PR, issue assigned to someone else: 0 writes + notice', W(w) === '[]' && w.notices.some(n => n.includes('#32') && n.includes('@alice')), W(w) + ' ' + JSON.stringify(w.notices)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#33'); addPr(w, 19, 'cjpurackal', 'Closes #33');
  const e = await fire(w, 'workflow_dispatch', { inputs: { dry_run: 'true' }, sender: { login: ME } });
  check('dispatch dry run logs core assignment and reserve: 0 writes', !e && W(w) === '[]' && w.notices.includes('dry run: would assign #33 to @cjpurackal') && w.notices.includes('dry run: would reserve #33'), W(w) + ' ' + JSON.stringify(w.notices));
  const v = world(); addIssue(v, 'kornia/kornia-rs#33'); addPr(v, 191, 'cjpurackal', 'Closes #33', { state: 'closed' });
  await prEvent(v, 'edited', 191);
  check('closed core PR: 0 writes', W(v) === '[]', W(v)); }

// Issue labels and the reserved line follow the assignees
{ const w = world(); addIssue(w, 'kornia/kornia-rs#40', [], { labels: ['assignment:requested', 'status:ready', 'triage', 'bug'] });
  await assign(w, 40, 'alice');
  check('assigned: request, triage and status cleared, in-progress set', W(w) === '["removeLabel #40 assignment:requested","removeLabel #40 status:ready","removeLabel #40 triage","addLabels #40 status:in-progress"]' && issue(w, 40).body === 'Issue text.', W(w));
  w.writes = []; await assign(w, 40, 'bob'); await unassign(w, 40, 'bob');
  check('unassign with one assignee left: 0 writes', W(w) === '[]', W(w));
  await unassign(w, 40, 'alice');
  check('last unassign: in-progress becomes ready', W(w) === '["removeLabel #40 status:in-progress","addLabels #40 status:ready"]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#42', [], { labels: ['status:blocked', 'assignment:requested', 'bug'] });
  await assign(w, 42, 'alice');
  check('assigned while blocked: blocked kept, no in-progress', W(w) === '["removeLabel #42 assignment:requested"]', W(w));
  w.writes = []; await unassign(w, 42, 'alice');
  check('unassigned while blocked: 0 writes', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#43', [], { labels: ['status:needs-data', 'status:in-progress'] });
  await assign(w, 43, 'alice');
  check('assigned with needs-data: stray in-progress dropped, needs-data kept', W(w) === '["removeLabel #43 status:in-progress"]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#44', ['alice'], { labels: ['status:blocked', 'status:in-progress'] });
  await unassign(w, 44, 'alice');
  check('last unassign while blocked: in-progress dropped, no ready', W(w) === '["removeLabel #44 status:in-progress"]', W(w)); }
{ const w = world(); const text = 'First line\r\n\r\nSecond line'; addIssue(w, 'kornia/kornia-rs#41', [], { body: text });
  await assign(w, 41, 'cjpurackal');
  check('core assignee: reserved line added', issue(w, 41).body === LINE(['cjpurackal']) + text && W(w).includes('update #41 body'), W(w));
  w.writes = []; await fire(w, 'issues', { action: 'assigned', issue: { number: 41 }, assignee: { login: 'cjpurackal' }, sender: { login: ME } });
  check('reserved line already there: 0 writes', W(w) === '[]', W(w));
  await assign(w, 41, 'edgarriba');
  check('second core assignee: line names both', issue(w, 41).body === LINE(['cjpurackal', 'edgarriba']) + text, issue(w, 41).body);
  await assign(w, 41, 'alice');
  check('core and outside assignee: no line, rest identical', issue(w, 41).body === text, issue(w, 41).body);
  await unassign(w, 41, 'alice'); w.writes = [];
  await unassign(w, 41, 'cjpurackal'); await unassign(w, 41, 'edgarriba');
  check('last core assignee removed: line gone, rest byte-identical', issue(w, 41).body === text && W(w).includes('update #41 body') && issue(w, 41).labels.includes('status:ready'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#42', [], { body: null });
  await assign(w, 42, 'edgarriba');
  check('null body: reserved line only', issue(w, 42).body === LINE(['edgarriba']), JSON.stringify(issue(w, 42).body)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#43', ['edgarriba']); addPr(w, 430, 'alice', 'Closes #43');
  await prEvent(w, 'opened', 430);
  const c = gate(w, 430)[0]?.body || '';
  check('outside PR on a core-assigned issue: closed with the reserved text', w.prs[430].state === 'closed' && c.includes('#43 is reserved for maintainer @edgarriba and is not open for outside PRs') && c.includes('`help wanted` or `good first issue` issue with no assignee') && !c.includes('Ask on the issue to be assigned') && c.includes('Do not open a new pull request'), c); }

// Review probes
{ const w = world(); addIssue(w, 'kornia/kornia-rs#90', ['alice'], { state: 'closed' }); addPr(w, 900, 'alice', 'Closes #90');
  await prEvent(w, 'opened', 900);
  check('linked issue closed: closed', w.prs[900].state === 'closed' && gate(w, 900)[0].body.includes('#90 is closed'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#91', ['bob', 'edgarriba']); addPr(w, 910, 'alice', 'Closes #91');
  await prEvent(w, 'opened', 910);
  const c = gate(w, 910)[0].body;
  check('issue co-assigned to core and outsider: not called reserved', c.includes('#91 is not assigned to @alice') && !c.includes('reserved'), c); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#92', [], { body: '**Reserved for maintainer** (@edgarriba): hand-edited\n\nRest.' });
  await assign(w, 92, 'cjpurackal');
  check('hand-edited reserved line without marker: replaced, one line', issue(w, 92).body === LINE(['cjpurackal']) + 'Rest.', issue(w, 92).body); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#93', [], { state: 'closed' }); addPr(w, 930, 'edgarriba', 'Closes #93');
  await prEvent(w, 'opened', 930);
  check('core PR linking a closed issue: no assignment', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#94', ['alice']); addPr(w, 940, 'alice', 'Closes #94'); xref(w, 94, [940]);
  await unassign(w, 94, 'alice');
  check('unassigned: the former assignee\'s open PR is closed', w.prs[940].state === 'closed' && gate(w, 940)[0].body.includes('#94 is not assigned to @alice'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#95', ['alice']); addPr(w, 950, 'alice', 'Fix.\n```text\nCloses #95\n```');
  await prEvent(w, 'opened', 950);
  check('link inside a code fence: not counted', gate(w, 950)[0]?.body.includes('it links no issue'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#96', [], { body: 'Old text.' });
  let reads = 0; w.onIssueGet = (o, r, n) => { if (n === 96 && ++reads === 2) w.issues['kornia/kornia-rs#96'].body = 'Edited by a person.'; };
  await assign(w, 96, 'edgarriba');
  check('body edited between read and write: edit kept', issue(w, 96).body === LINE(['edgarriba']) + 'Edited by a person.', issue(w, 96).body); }

{ const w = world(); addIssue(w, 'kornia/kornia-rs#97', ['edgarriba']); addPr(w, 970, 'edgarriba', 'Closes #97'); xref(w, 97, [970]);
  await unassign(w, 97, 'edgarriba');
  check('core maintainer unassigns themselves: not assigned back', issue(w, 97).assignees.length === 0 && !W(w).includes('addAssignees'), W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#99', ['ducha-aiki']); addPr(w, 990, 'bob', 'Closes #99');
  await fire(w, 'workflow_dispatch', { inputs: { dry_run: 'false' }, sender: { login: ME } });
  const c = gate(w, 990)[0].body;
  check('sweep close on a reserved issue: reserved text, not the ask-to-be-assigned text', c.includes('is reserved for maintainer @ducha-aiki') && c.includes('`help wanted` or `good first issue` issue with no assignee') && !c.includes('ask a maintainer to assign it to you'), c); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#89'); addPr(w, 890, 'bob', 'Closes #89');
  let reads = 0; w.onIssueGet = (o, r, n) => { if (n === 89 && ++reads === 2) { w.issues['kornia/kornia-rs#89'].assignees.push({ login: 'bob' }); w.issueEvents['kornia/kornia-rs#89'] = [{ event: 'assigned', assignee: { login: 'bob' }, assigner: { login: ME } }]; } };
  w.issues['kornia/kornia-rs#89'].labels = ['status:in-progress'];
  await fire(w, 'workflow_dispatch', { inputs: { dry_run: 'false' }, sender: { login: ME } });
  check('live summary leaves out a PR the re-check reopened', w.prs[890].state === 'open' && w.summary.includes('Did close 0 pull requests'), w.summary); }

// Open pull request limit for outside contributors
{ const w = world(); addIssue(w, 'kornia/kornia-rs#300', ['alice']); for (const n of [301, 302]) addPr(w, n, 'alice', 'Closes #300');
  addPr(w, 303, 'alice', 'Closes #300', { draft: true });
  await prEvent(w, 'opened', 303);
  check('3rd open PR (a draft): passes', w.prs[303].state === 'open' && W(w) === '[]', W(w));
  addPr(w, 304, 'alice', 'Closes #300'); addPr(w, 305, 'alice', 'Closes #300', { state: 'closed', merged: true });
  await prEvent(w, 'opened', 304);
  const c = gate(w, 304)[0]?.body || '';
  check('4th open PR: closed with the limit text', w.prs[304].state === 'closed' && c.includes('@alice already has 3 open pull requests in this repository; finish or close one first') && c.includes('edit this description to run the check again') && !c.includes('Ask on the issue'), c);
  check('4th open PR: limit cited from CONTRIBUTING.md, not AI_POLICY.md', c.includes('/blob/main/CONTRIBUTING.md') && !c.includes('AI_POLICY'), c);
  w.prs[301].state = 'closed'; w.writes = [];
  await prEvent(w, 'edited', 304);
  check('another PR closed, description edited: reopened, reason not an assignment', w.prs[304].state === 'open' && gate(w, 304).length === 1 && gate(w, 304)[0].body.includes('Reopened: the check passes now.'), gate(w, 304)[0].body); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#340'); for (const n of [341, 342, 343]) addPr(w, n, 'alice', '', { draft: true }); addPr(w, 344, 'alice', 'Closes #340');
  await prEvent(w, 'opened', 344);
  const c = gate(w, 344)[0]?.body || '';
  check('limit and an unassigned issue: both reasons, limit sentence kept', c.includes('finish or close one first; #340 is not assigned to @alice') && c.includes('edit this description to run the check again'), c);
  const v = world(); addIssue(v, 'kornia/kornia-rs#350', ['alice']); for (const n of [351, 352, 353, 354]) addPr(v, n, 'alice', 'Closes #350');
  await fire(v, 'workflow_dispatch', { inputs: { dry_run: 'false' }, sender: { login: ME } });
  const d = gate(v, 351)[0]?.body || '';
  check('sweep close for the limit alone: limit text, not the one-time cleanup text', v.prs[351].state === 'closed' && d.includes('edit this description') && !d.includes('one-time cleanup'), d); }
{ const w = world(); addPr(w, 310, 'bob', 'no link'); for (const n of [311, 312, 313]) addPr(w, n, 'bob', 'no link', { state: 'closed' }); addPr(w, 314, 'bob', 'other repo PRs do not count');
  await prEvent(w, 'opened', 310);
  check('closed PRs do not count toward the limit', !gate(w, 310)[0].body.includes('open pull requests'), gate(w, 310)[0].body); }
{ const w = world(); for (const n of [320, 321, 322, 323, 324]) addPr(w, n, 'ducha-aiki', '');
  for (const n of [320, 321, 322, 323, 324]) await prEvent(w, 'opened', n);
  check('core author with 5 open PRs: 0 writes', W(w) === '[]', W(w)); }

// A core maintainer's new issue starts reserved
const opened = (w, n, who) => fire(w, 'issues', { action: 'opened', issue: { number: n, user: { login: who } }, sender: { login: who } });
{ const w = world(); addIssue(w, 'kornia/kornia-rs#400', [], { labels: ['bug', 'status:ready'] });
  const e = await opened(w, 400, 'Ducha-Aiki');
  check('core opener, no assignee: assigned and reserved', !e && W(w) === '["addAssignees #400 Ducha-Aiki","removeLabel #400 status:ready","addLabels #400 status:in-progress","update #400 body"]' && issue(w, 400).body === LINE(['Ducha-Aiki']) + 'Issue text.', W(w)); }
for (const label of ['help wanted', 'Good First Issue']) {
  const w = world(); addIssue(w, 'kornia/kornia-rs#401', [], { labels: [label, 'status:ready'] });
  await opened(w, 401, 'edgarriba');
  check(`core opener with '${label}': not assigned`, W(w) === '[]' && issue(w, 401).assignees.length === 0, W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#402', ['alice'], { labels: ['status:in-progress'] });
  await opened(w, 402, 'edgarriba');
  check('core opener, already assigned: 0 writes', W(w) === '[]', W(w));
  const v = world(); addIssue(v, 'kornia/kornia-rs#403');
  await opened(v, 403, 'alice');
  check('non-core opener: 0 writes', W(v) === '[]' && issue(v, 403).assignees.length === 0, W(v)); }

// One reply to an outside ask that cannot be granted
const say = (w, n, who, body, extra = {}) => fire(w, 'issue_comment', { action: 'created', issue: { number: n, ...extra }, comment: { id: 1, user: { login: who, type: extra.type || 'User' }, body }, sender: { login: who } });
const asks = (w, n) => (w.comments[n] || []).filter(c => c.user.login === BOT && c.body.includes('<!-- assignment-ask:'));
{ const w = world(); addIssue(w, 'kornia/kornia-rs#500', ['edgarriba']);
  const e = await say(w, 500, 'Alice', 'Hi, can I work on this?');
  const c = asks(w, 500)[0]?.body || '';
  check('ask on a reserved issue: one reply', !e && W(w) === '["createComment #500"]' && c.includes('<!-- assignment-ask:alice -->') && c.includes('reserved for a core maintainer') && c.includes('label%3A%22help%20wanted%22%20no%3Aassignee') && c.includes('label%3A%22good%20first%20issue%22%20no%3Aassignee') && c.includes('AI_POLICY.md#6-ask-to-be-assigned-before-you-work') && !c.includes('@edgarriba'), c);
  w.writes = []; await say(w, 500, 'alice', 'Please assign this to me!');
  check('second ask by the same person: no second reply', W(w) === '[]', W(w));
  await say(w, 500, 'bob', 'I would like to work on this.');
  check('ask by another person: their own reply', W(w) === '["createComment #500"]' && asks(w, 500).length === 2, W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#501', ['carol']);
  await say(w, 501, 'alice', 'assign me');
  check('ask on an issue assigned to someone else: taken reply', asks(w, 501)[0]?.body.includes('already assigned to someone else'), W(w));
  const v = world(); addIssue(v, 'kornia/kornia-rs#502', ['alice']);
  await say(v, 502, 'alice', 'assign me');
  check('ask by the assignee: no reply', W(v) === '[]', W(v)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#503');
  await say(w, 503, 'alice', 'Can I take this?');
  check('ask on an open issue under the limits: no reply', W(w) === '[]', W(w));
  for (const b of ['This also fails on arm64.', 'I will take a look at the logs.', 'Taking this into account, the fix is small.', 'How can I take a screenshot?', '> can I work on this?\nSame here, the bug reproduces.', '`assign me`', 'May I take this opportunity to thank you for the fix.', 'Can I take it that this is fixed on main?', 'Please assign a reviewer to #12.']) {
    const v = world(); addIssue(v, 'kornia/kornia-rs#504', ['edgarriba']);
    await say(v, 504, 'alice', b);
    check(`not an ask: ${JSON.stringify(b)}: no reply`, W(v) === '[]', W(v));
  } }
{ for (const b of ['/assign', 'Could I pick up this one?', 'I\'ll take it.', 'Taking this!', 'I’d love to work on this issue', 'Kindly assign it to me', 'Can I work on this issue if nobody is?', 'Please assign this.']) {
    const v = world(); addIssue(v, 'kornia/kornia-rs#505', ['edgarriba']);
    await say(v, 505, 'alice', b);
    check(`ask: ${JSON.stringify(b)}: one reply`, W(v) === '["createComment #505"]', W(v));
  } }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#506', ['edgarriba']);
  await say(w, 506, 'ducha-aiki', 'can I take this?'); await say(w, 506, 'renovate[bot]', 'assign me', { type: 'Bot' }); await say(w, 506, 'dependabot[bot]', 'assign me');
  check('core or bot commenter: no reply', W(w) === '[]', W(w));
  addPr(w, 507, 'alice', 'Closes #506');
  await say(w, 507, 'bob', 'Can I work on this?', { pull_request: {} });
  check('comment on a pull request: ignored', W(w) === '[]', W(w)); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#510'); for (const n of [511, 512, 513]) addPr(w, n, 'alice', '');
  await say(w, 510, 'alice', 'Can I work on this?');
  const c = asks(w, 510)[0]?.body || '';
  check('ask at the open PR limit: finish-first reply', W(w) === '["createComment #510"]' && c.includes('3 open pull requests and 0 open assigned issues') && c.includes('finish or close your current work first, then ask again') && !c.includes('reserved'), c);
  const v = world(); addIssue(v, 'kornia/kornia-rs#520'); addIssue(v, 'kornia/kornia-rs#521', ['alice']); addIssue(v, 'kornia/kornia-rs#522', ['alice']);
  await say(v, 520, 'alice', 'Can I work on this?');
  check('ask holding 2 assigned issues: finish-first reply', (asks(v, 520)[0]?.body || '').includes('2 open assigned issues'), W(v));
  const u = world(); addIssue(u, 'kornia/kornia-rs#530'); addIssue(u, 'kornia/kornia-rs#531', ['alice']); addPr(u, 532, 'alice', ''); addPr(u, 533, 'alice', '');
  await say(u, 530, 'alice', 'Can I work on this?');
  check('ask under both limits on an open issue: no reply', W(u) === '[]', W(u)); }
{ const HIGH = { labels: ['Risk:High', 'status:ready'] }, HAND = 'a core maintainer picks who works on it and assigns it by hand';
  const w = world(); addIssue(w, 'kornia/kornia-rs#540', [], HIGH);
  const e = await say(w, 540, 'alice', 'Can I work on this?');
  const c = asks(w, 540)[0]?.body || '';
  check('ask on a risk:high issue: one hand-assigned reply with the open queues', !e && W(w) === '["createComment #540"]' && c.includes('<!-- assignment-ask:alice -->') && c.includes(HAND) && c.includes('label%3A%22help%20wanted%22%20no%3Aassignee') && c.includes('label%3A%22good%20first%20issue%22%20no%3Aassignee'), c || String(e));
  w.writes = []; await say(w, 540, 'alice', 'Please assign this to me!');
  check('second ask on a risk:high issue: no second reply', W(w) === '[]' && asks(w, 540).length === 1, W(w));
  w.writes = []; await say(w, 540, 'ducha-aiki', 'Can I take this?');
  check('core ask on a risk:high issue: no reply', W(w) === '[]', W(w));
  const v = world(); addIssue(v, 'kornia/kornia-rs#541', [], HIGH); for (const n of [542, 543, 544]) addPr(v, n, 'alice', '');
  await say(v, 541, 'alice', 'Can I work on this?');
  const d = asks(v, 541)[0]?.body || '';
  check('ask on a risk:high issue at the limits: only the hand-assigned reason', W(v) === '["createComment #541"]' && d.includes(HAND) && !d.includes('ask again'), d);
  const u = world(); addIssue(u, 'kornia/kornia-rs#545', ['carol'], { labels: ['risk:high', 'status:in-progress'] });
  await say(u, 545, 'alice', 'Can I work on this?');
  const t = asks(u, 545)[0]?.body || '';
  check('ask on a taken risk:high issue: only the taken reason', W(u) === '["createComment #545"]' && t.includes('already assigned to someone else') && !t.includes(HAND), t); }
{ const w = world(); addIssue(w, 'kornia/kornia-rs#550', [], { labels: ['risk:high', 'status:ready'] }); addPr(w, 551, 'alice', 'Closes #550'); addPr(w, 552, 'bob', 'Closes #550');
  await assign(w, 550, 'alice'); await prEvent(w, 'opened', 551);
  check('hand-assigned outsider on a risk:high issue: PR stays open, label kept', w.prs[551].state === 'open' && gate(w, 551).length === 0 && issue(w, 550).labels.includes('risk:high'), W(w));
  await prEvent(w, 'opened', 552);
  check('unassigned outsider on a risk:high issue: PR closed as before', w.prs[552].state === 'closed' && gate(w, 552)[0].body.includes('#550 is not assigned to @bob'), W(w)); }

let bad = 0;
for (const r of results) { if (!r.ok) bad++; console.log(`${r.ok ? 'PASS' : 'FAIL'} ${r.name}${r.ok ? '' : '  ' + r.detail}`); }
console.log(`${results.length - bad}/${results.length} passed`);
process.exit(bad ? 1 : 0);
