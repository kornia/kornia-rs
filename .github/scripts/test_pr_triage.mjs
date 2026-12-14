// Offline test for pr_triage.mjs with a mocked GitHub API: labels, risk, comment, board, dry run
// and the issue-assignment gate's dry-run contract, run from the real workflow YAML. Rules are
// tested on a config of their own; this repository's config is checked against its tracked files.
// Usage: node .github/scripts/test_pr_triage.mjs
import fs from 'node:fs';
import { execFileSync } from 'node:child_process';
import { triage, revokeDefaults, answered, parseResult, escapeText, globToRegExp, onlyComments, readOnly, assignmentProblems, riskReasons, coreFromGate, agentLimitReached, AUTHOR, MAINTAINER, PROGRESS, RISK, MARK, BOARD_MARK } from './pr_triage.mjs';

const OWNER = 'kornia', REPO = 'kornia-slam', BOT = 'github-actions[bot]';
const NOW = Date.parse('2026-12-08T12:00:00Z');
const RECENT = '2026-12-07T12:00:00Z', OLD = '2026-10-01T12:00:00Z';
const REQUIRED = ['Rustfmt', 'Test (workspace-default)'];
const GATE_YAML = fs.readFileSync(new URL('../workflows/issue-assignment.yml', import.meta.url), 'utf8');
const GOLDEN = (verdict, extra = {}) => JSON.stringify({ schema: 1, verdict, rows: { vio: verdict === 'identical' ? 'identical' : 'changed' }, first_diff_line: verdict === 'identical' ? null : 12, frame_ms_p50_base: 40.1, frame_ms_p50_head: 40.3, ...extra });
const HIGH = 'crates/core/src/track.rs', LOW = 'apps/cli/src/main.rs';
const CONFIG = {
  comment: false, sectionCap: 15, quickLines: 200, lapseDays: 7, staleDays: 30, agentReviewLimit: 3, minRemaining: 300,
  goldenCheck: 'Golden (default output)', benchCheck: 'Bench (base vs head)', defaultsLabel: 'changes-defaults',
  gateFiles: ['.github/**', '**/CODEOWNERS'], dependencyFiles: ['**/Cargo.toml', '**/Cargo.lock'],
  risk: {
    always: ['changelog.d/*.breaking.md'],
    high: ['crates/{core,solver}/src/**', 'crates/imgproc/src/pyramid{.rs,/**}', '**/{avx2,*cuda*}.rs', 'configs/**'],
    exempt: ['**/{tests,benches,examples}/**', '**/{tests,bench,*_tests}.rs', '**/*.md'],
    source: ['crates/**/*.rs'], touched: ['\\bunsafe\\b', '\\btarget_feature\\b'], removed: ['^pub\\s+(?:unsafe\\s+)?(?:fn|struct)\\b'],
  },
};
const ISSUE_BASE = 500;

let failures = 0;
const check = (name, ok, detail = '') => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}${ok ? '' : ' :: ' + detail}`);
  if (!ok) failures++;
};

function world() {
  return { older: {}, labelError: null, head: {}, unread: {}, remaining: 900, manyThreads: {}, prs: {}, files: {}, checks: {}, notes: {}, reviews: {}, comments: {}, commits: {}, events: {}, threads: {}, decision: {}, waiting: {}, issues: {}, board: [], writes: [], rules: REQUIRED, classic: [], nextId: 1000 };
}

// A pull request whose checks all passed and whose golden result is identical.
function addPr(w, n, login, opts = {}) {
  const sha = `sha${n}`;
  w.prs[n] = {
    number: n, title: opts.title || `PR ${n}`, user: { login, type: opts.type || 'User' }, state: 'open',
    body: opts.body ?? `Closes #${n + 500}`, draft: Boolean(opts.draft), base: { ref: opts.base || 'main' }, head: { sha },
    labels: (opts.labels || []).map(name => ({ name })), mergeable: opts.mergeable ?? true, merged: false,
    additions: opts.additions ?? 10, deletions: 2, created_at: opts.activity || RECENT,
  };
  w.issues[n + ISSUE_BASE] = { number: n + ISSUE_BASE, title: `Issue ${n + ISSUE_BASE}`, created_at: OLD, user: { login: 'edgarriba' }, state: 'open', assignees: [{ login }], labels: [{ name: 'status:in-progress' }], body: 'Issue text.', events: [{ event: 'assigned', created_at: opts.assigned || RECENT, actor: { login: 'edgarriba' }, assignee: { login }, assigner: { login: 'edgarriba' } }] };
  w.files[n] = (opts.files || [LOW]).map(f => (typeof f === 'string' ? { filename: f, patch: '@@ -1 +1 @@\n+let x = 1;' } : f));
  w.unread[n] = opts.unread || 0;
  const id = w.nextId++;
  w.checks[sha] = [
    ...REQUIRED.map((name, k) => ({ id: id * 10 + k, name, status: 'completed', conclusion: opts.red === name ? 'failure' : 'success' })),
    { id: id * 10 + 5, name: 'Golden (default output)', status: 'completed', conclusion: opts.golden === 'changed' ? 'failure' : 'success' },
  ];
  w.notes[id * 10 + 5] = [{ title: 'golden-result', message: opts.goldenMessage ?? GOLDEN(opts.golden || 'identical') }];
  w.reviews[n] = opts.reviews || [];
  w.comments[n] = [];
  w.commits[n] = (opts.commits || [{ date: opts.activity || RECENT }]).map((c, k) => ({ commit: { oid: c.oid || `c${k}`, committedDate: c.date, parents: { totalCount: c.merge ? 2 : 1 } } }));
  w.events[n] = opts.events || [];
  w.threads[n] = opts.unresolved || 0;
  w.decision[n] = opts.decision || null;
}

// An open issue without a linked pull request; `assigned` and `asked` are event dates.
function addIssue(w, n, opts = {}) {
  w.issues[n] = { number: n, title: opts.title || `Issue ${n}`, user: { login: opts.by || 'edgarriba' }, state: 'open', assignees: (opts.to || []).map(login => ({ login })), labels: (opts.labels || []).map(name => ({ name })), body: '', created_at: opts.created || OLD, events: [
    ...(opts.assigned ? opts.to.map(login => ({ event: 'assigned', created_at: opts.assigned, assignee: { login }, assigner: { login: 'edgarriba' } })) : []),
    ...(opts.asked ? [{ event: 'labeled', created_at: opts.asked, label: { name: 'assignment:requested' } }] : []),
  ] };
}

const err = (status) => Object.assign(new Error(`HTTP ${status}`), { status });
function mock(w) {
  const wr = (s) => w.writes.push(s);
  const labelsOf = (n) => (w.prs[n] ? w.prs[n].labels : []);
  const rest = {
    pulls: {
      list: async () => ({ data: Object.values(w.prs).filter(p => p.state === 'open').map(p => structuredClone(p)) }),
      get: async ({ pull_number }) => ({ data: structuredClone(w.prs[pull_number]) }),
      listFiles: async ({ pull_number }) => ({ data: w.files[pull_number] }),
      update: async () => { throw new Error('unexpected pulls.update'); },
    },
    checks: {
      listForRef: async ({ ref }) => ({ data: w.checks[ref] || [] }),
      listAnnotations: async ({ check_run_id }) => ({ data: w.notes[check_run_id] || [] }),
    },
    actions: { listWorkflowRunsForRepo: async ({ head_sha }) => ({ data: { total_count: w.waiting[head_sha] ? 1 : 0 } }) },
    issues: {
      get: async ({ issue_number }) => {
        const i = w.issues[issue_number];
        if (!i) throw err(404);
        return { data: structuredClone(i) };
      },
      listEvents: async ({ issue_number }) => ({ data: w.events[issue_number] || w.issues[issue_number]?.events || [] }),
      listEventsForTimeline: async () => ({ data: [] }),
      listComments: async ({ issue_number }) => ({ data: structuredClone(w.comments[issue_number] || []) }),
      listForRepo: async () => ({ data: [
        ...structuredClone(w.board),
        ...Object.values(w.issues).map(i => structuredClone(i)),
        ...Object.values(w.prs).map(p => ({ number: p.number, pull_request: {} })),
      ] }),
      addLabels: async ({ issue_number, labels }) => { wr(`add ${labels} #${issue_number}`); labelsOf(issue_number).push(...labels.map(name => ({ name }))); (w.events[issue_number] ||= []).push(...labels.map(name => ({ event: 'labeled', actor: { login: BOT }, label: { name } }))); return { data: {} }; },
      removeLabel: async ({ issue_number, name }) => {
        wr(`remove ${name} #${issue_number}`);
        const l = labelsOf(issue_number), k = l.findIndex(x => x.name === name);
        if (w.labelError) throw err(w.labelError);
        if (k < 0) throw err(404);
        l.splice(k, 1); return { data: {} };
      },
      createComment: async ({ issue_number, body }) => { wr(`comment #${issue_number}`); w.comments[issue_number].push({ id: w.nextId++, user: { login: BOT }, body }); return { data: {} }; },
      updateComment: async ({ comment_id, body }) => {
        wr(`edit comment ${comment_id}`);
        Object.values(w.comments).flat().find(c => c.id === comment_id).body = body; return { data: {} };
      },
      create: async ({ title, body }) => { wr(`create issue ${title}`); const i = { number: 999, node_id: 'N999', user: { login: BOT }, labels: [], assignees: [], state: 'open', body, title }; w.board.push(i); return { data: i }; },
      update: async ({ issue_number, body }) => { wr(`update issue #${issue_number}`); w.board.find(i => i.number === issue_number).body = body; return { data: {} }; },
    },
  };
  return {
    rest,
    paginate: async (fn, params) => (await fn(params)).data,
    hook: { before: (_, fn) => { w.onRequest = fn; } },
    request: async (route, p) => {
      if (route === 'GET /rate_limit') return { data: { resources: { core: { remaining: w.remaining } } } };
      if (route === 'GET /search/issues') return { data: { total_count: p.q.includes('veteran') ? 7 : 0 } };
      if (route.startsWith('GET /repos/{owner}/{repo}/rules/branches/')) return { data: [{ type: 'required_status_checks', parameters: { required_status_checks: w.rules.map(context => ({ context })) } }] };
      if (route === 'GET /repos/{owner}/{repo}/branches/{branch}') return { data: { protection: { required_status_checks: { contexts: w.classic } } } };
      throw new Error(`unexpected ${route}`);
    },
    graphql: async (q, v) => {
      if (q.startsWith('mutation')) { wr('pin'); return {}; }
      // `older` holds earlier pages of reviews, newest page first; a cursor is an index into it.
      // The mock answers in full, so a query that stops asking for a field must fail here.
      const asks = v.c === undefined ? ['headRefOid', 'reviews(last:100)', 'hasPreviousPage startCursor', 'commits(last:100){nodes{commit{oid committedDate parents{totalCount}}}}'] : ['reviews(last:100,before:$c)', 'hasPreviousPage startCursor'];
      for (const part of asks) if (!q.includes(part)) throw new Error(`the query lacks ${part}`);
      const older = w.older[v.n] || [], page = v.c === undefined ? 0 : Number(v.c) + 1;
      const reviews = { pageInfo: { hasPreviousPage: page < older.length, startCursor: String(page) }, nodes: page ? older[page - 1] : w.reviews[v.n] };
      if (page) return { repository: { pullRequest: { reviews } } };
      const p = w.prs[v.n];
      return { repository: { pullRequest: {
        headRefOid: w.head[v.n] || p.head.sha, additions: p.additions, deletions: p.deletions, changedFiles: w.files[v.n].length + w.unread[v.n],
        mergeable: { true: 'MERGEABLE', false: 'CONFLICTING' }[p.mergeable] || 'UNKNOWN', reviewDecision: w.decision[v.n],
        reviewThreads: { pageInfo: { hasNextPage: Boolean(w.manyThreads[v.n]) }, nodes: Array.from({ length: w.threads[v.n] }, () => ({ isResolved: false })) },
        reviews, commits: { nodes: w.commits[v.n] },
      } } };
    },
  };
}

function coreMock() {
  const c = { summary: '', warnings: [] };
  c.info = () => {}; c.notice = () => {}; c.warning = (m) => c.warnings.push(m);
  c.summary = { text: '', addRaw(t) { this.text += t; return this; }, async write() { return this; } };
  return c;
}

const context = (extra = {}) => ({ repo: { owner: OWNER, repo: REPO }, eventName: 'schedule', payload: { repository: { default_branch: 'main' } }, ...extra });
async function run(w, { live = true, ctx = context(), config = CONFIG } = {}) {
  const core = coreMock();
  w.writes = [];
  const r = await triage({ github: mock(w), context: ctx, core, gateYaml: GATE_YAML, config, live, now: NOW });
  return { ...r, core };
}
const labels = (w, n) => w.prs[n].labels.map(l => l.name).filter(l => [AUTHOR, MAINTAINER, PROGRESS, RISK].includes(l) || l.startsWith('triage:'));
const COMMENTS = { ...CONFIG, comment: true };
// The board lines under one heading.
const section = (board, title) => (board.split(`### ${title}`)[1] || '').split('\n### ')[0];
const throws = async (fn, re) => { try { await fn(); return false; } catch (e) { return re.test(e.message); } };
const comment = (w, n) => w.comments[n].find(c => c.body.startsWith(MARK));

// Every turn, exactly one each, core and bot pull requests unlabelled, and a second run writes nothing.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob', { golden: 'changed' });
  addPr(w, 3, 'carol', { labels: ['status:blocked'] });
  addPr(w, 4, 'dave', { red: 'Rustfmt', activity: OLD });
  addPr(w, 5, 'erin', { files: ['.github/workflows/pr-gates.yml'] });
  addPr(w, 6, 'frank', { body: 'No issue here.' });
  addPr(w, 7, 'grace', { draft: true, labels: [AUTHOR, MAINTAINER, 'triage:blocked'] });
  addPr(w, 8, 'veteran', { unresolved: 2, labels: [MAINTAINER] });
  addPr(w, 9, 'cjpurackal', { labels: ['triage:ready-for-human'], files: [HIGH] });
  addPr(w, 10, 'dependabot[bot]', { type: 'Bot', files: [HIGH] });
  const r = await run(w, { config: COMMENTS });
  check('ready: waiting on a maintainer', labels(w, 1).join() === MAINTAINER, labels(w, 1));
  check('golden changed: waiting on the author, high risk', labels(w, 2).join() === `${AUTHOR},${RISK}` && comment(w, 2).body.includes('golden: changed') && comment(w, 2).body.includes('AI_POLICY.md section 2'), labels(w, 2));
  check('blocked is a board state, not a label', labels(w, 3).join() === MAINTAINER && /Blocked \(2\): #3 #6/.test(r.board), r.board);
  check('stale is a board state, not a label', labels(w, 4).join() === AUTHOR && /Stale, no author activity for 30 days \(1\): #4/.test(r.board), r.board);
  check('gate files: a maintainer acts, golden not trusted', labels(w, 5).join() === MAINTAINER && comment(w, 5).body.includes('not trusted') && section(r.board, 'Needs a maintainer action').includes('- #5 '), r.board);
  check('the assignment gate would close it', comment(w, 6).body.includes('assignment: it links no issue'), comment(w, 6)?.body);
  check('draft: in progress, other turns and retired labels removed', labels(w, 7).join() === PROGRESS, labels(w, 7));
  check('unresolved threads replace waiting:maintainer; merged PRs counted', labels(w, 8).join() === AUTHOR && comment(w, 8).body.includes('| Merged PRs in the org | 7 |'), comment(w, 8)?.body);
  check('core PR: retired label removed, nothing added, no comment', labels(w, 9).length === 0 && !comment(w, 9), labels(w, 9));
  check('bot PR: no label, no comment', labels(w, 10).length === 0 && !comment(w, 10));
  check('one comment per outside PR', [1, 2, 3, 4, 5, 6, 7, 8].every(n => w.comments[n].filter(c => c.body.startsWith(MARK)).length === 1));
  check('board created and pinned once', w.board.length === 1 && w.writes.includes('pin') && w.board[0].body.startsWith(BOARD_MARK), w.writes);
  const again = await run(w, { config: COMMENTS });
  check('second run: 0 writes', again.writes === 0 && w.writes.length === 0, w.writes);
  w.prs[2].labels.push({ name: 'changes-defaults' });
  w.checks.sha2[2].conclusion = 'success';
  w.notes[w.checks.sha2[2].id] = [{ title: 'golden-result', message: GOLDEN('changed-allowed') }];
  await run(w, { config: COMMENTS });
  check('golden changed-allowed: a maintainer reviews, still high risk, comment edited once', labels(w, 2).sort().join() === `${RISK},${MAINTAINER}` && w.writes.filter(x => x.startsWith('edit comment')).length === 1, w.writes);
}

// Comments are off by config: labels and the board are the only writes.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob', { files: [HIGH] });
  await run(w);
  check('no comments by default', !w.writes.some(x => x.includes('comment')) && w.writes.length === 5, w.writes);
  const again = await run(w);
  check('second run without comments: 0 writes', again.writes === 0 && w.writes.length === 0, w.writes);
}

// Dry run: nothing written, intended writes in the job summary.
{
  const w = world();
  addPr(w, 1, 'alice', { files: [HIGH] });
  addPr(w, 2, 'edgarriba');
  const r = await run(w, { live: false, config: COMMENTS });
  check('dry run: 0 API writes', w.writes.length === 0, w.writes);
  check('dry run: summary lists the intended writes', [`would add ${MAINTAINER} to #1`, `would add ${RISK} to #1`, 'would comment on #1', 'would create the board issue'].every(x => r.core.summary.text.includes(x)), r.core.summary.text);
}

// Annotations are data: garbage and injected text read as unreadable and are never echoed.
{
  check('parse: valid golden', parseResult(GOLDEN('identical'), 'golden')?.verdict === 'identical');
  check('parse: unknown verdict', parseResult(GOLDEN('fine'), 'golden') === null);
  check('parse: string where a number goes', parseResult(GOLDEN('changed', { first_diff_line: '1; rm -rf' }), 'golden') === null);
  check('parse: unknown row', parseResult(GOLDEN('identical', { rows: { evil: 'identical' } }), 'golden') === null);
  check('parse: not JSON', parseResult('<img src=x> @everyone', 'golden') === null);
  check('parse: bench', parseResult('{"verdict":"regress","worst_slowdown":0.08}', 'bench')?.verdict === 'regress' && parseResult('{"verdict":"ok","worst_slowdown":"x"}', 'bench') === null);
  const w = world();
  addPr(w, 1, 'mallory', { goldenMessage: '{"schema":1,"verdict":"identical","rows":{"vio":"identical"},"first_diff_line":"@everyone <script>"}', title: 'Fix @everyone <b>|x|</b>' });
  await run(w, { config: COMMENTS });
  const body = comment(w, 1).body;
  check('injected annotation: unreadable, waiting on the author, not echoed', labels(w, 1).join() === AUTHOR && body.includes('| Golden (default output) | unreadable |') && !body.includes('everyone'), body);
  const t = world();
  addPr(t, 1, 'mallory', { title: 'Fix @everyone <b>|x|</b> &commat;team' });
  const b = await run(t);
  check('a mention written as an entity is escaped', b.board.includes('\\&commat;team'), b.board);
  check('board title escaped, no mention', !b.board.includes('@everyone') && b.board.includes('\\<b\\>'), b.board);
  check('no link from a title', escapeText('see HTTPS://x.io and www.x.io or WWW.x.io') === 'see HTTPS\\://x.io and www\\.x.io or WWW\\.x.io', escapeText('see HTTPS://x.io and www.x.io or WWW.x.io'));
  check('escapeText caps length', escapeText('x'.repeat(200)).length === 80);
}

// changes-defaults: a job of its own drops it on a push by a non-core account.
{
  const push = async (w, n, sender, { live = true, action = 'synchronize', eventName = 'pull_request_target' } = {}) => {
    w.writes = [];
    const core = coreMock();
    const ctx = context({ eventName, payload: { action, pull_request: { number: n, labels: w.prs[n].labels }, sender: { login: sender } } });
    return { ...await revokeDefaults({ github: mock(w), context: ctx, core, gateYaml: GATE_YAML, config: CONFIG, live }), core };
  };
  const w = world();
  addPr(w, 1, 'alice', { labels: ['changes-defaults', 'bug'] });
  addPr(w, 2, 'bob');
  const dropped = 'remove changes-defaults #1';
  w.remaining = 0;
  for (const [name, args] of [['core push', [1, 'ducha-aiki']], ['another event of the pull request', [1, 'alice', { action: 'labeled' }]], ['another event type', [1, 'alice', { eventName: 'workflow_run' }]], ['no such label', [2, 'bob']], ['dry run', [1, 'alice', { live: false }]]]) {
    await push(w, ...args);
    check(`revoke, ${name}: 0 writes`, w.writes.length === 0, w.writes);
  }
  check('revoke, dry run: the intended write is in the summary', (await push(w, 1, 'alice', { live: false })).core.summary.text.includes('would remove changes-defaults from #1'));
  for (const who of ['alice', 'ducha-aiki']) {
    const o = world();
    addPr(o, 1, 'alice', { labels: ['changes-defaults'] });
    await push(o, 1, who, { action: 'reopened' });
    check(`revoke, reopened by ${who}: dropped`, o.writes.join() === dropped, o.writes);
  }
  const r = await push(w, 1, 'alice');
  check('revoke, non-core push with the budget spent: dropped, nothing else', w.writes.join() === dropped && r.writes === 1 && w.prs[1].labels.map(l => l.name).join() === 'bug', w.writes);
  w.remaining = 900;
  w.events[1] = [{ event: 'labeled', actor: { login: 'edgarriba' }, label: { name: 'changes-defaults' } }, { event: 'unlabeled', actor: { login: BOT }, label: { name: 'changes-defaults' } }];
  await run(w, { config: COMMENTS });
  check('the comment says why changes-defaults is gone', comment(w, 1).body.includes('label that allows changed defaults was removed') && !comment(w, 2).body.includes('changed defaults'), comment(w, 1).body);
  addPr(w, 3, 'carol', { labels: ['changes-defaults'] });
  await run(w, { ctx: context({ eventName: 'pull_request_target', payload: { action: 'synchronize', pull_request: { number: 3, labels: w.prs[3].labels }, sender: { login: 'carol' }, repository: { default_branch: 'main' } } }) });
  check('the full run leaves changes-defaults to that job', !w.writes.some(x => x.includes('changes-defaults')), w.writes);
}

// Removing a label that is already gone is fine; any other error stops the run.
{
  const w = world();
  addPr(w, 1, 'alice', { labels: [AUTHOR] });
  w.labelError = 404;
  const gone = await run(w).then(() => true, () => false);
  check('label removal: a 404 is tolerated', gone && w.writes.includes(`remove ${AUTHOR} #1`) && w.board.length === 1, w.writes);
  for (const status of [403, 500]) {
    const v = world();
    addPr(v, 1, 'alice', { labels: [AUTHOR] });
    v.labelError = status;
    check(`label removal: a ${status} stops the run`, await throws(() => run(v), new RegExp(`HTTP ${status}`)) && v.board.length === 0);
  }
}

// The assignment gate's dry-run contract, from the real YAML: its summary lines are parsed.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob', { body: 'Closes #900' });
  const r = await run(w, { live: false });
  check('gate contract: unassigned link parsed from the real gate', r.log.some(l => l.startsWith('#2 @bob: blocked, waiting:maintainer (assignment: \\#900 does not exist')), r.log.join('\n'));
  check('gate contract: no warnings', r.core.warnings.length === 0, r.core.warnings);
}

// Globs, exemptions and patch rules.
{
  const risky = (f, changed = 1) => riskReasons([typeof f === 'string' ? { filename: f, patch: '+x' } : f], changed, CONFIG.risk).length > 0;
  const glob = (g, f) => globToRegExp(g).test(f);
  check('glob: ** spans directories, * does not', glob('a/**', 'a/b/c.rs') && glob('**/x.rs', 'x.rs') && glob('**/x.rs', 'a/b/x.rs') && glob('a/*.rs', 'a/b.rs') && !glob('a/*.rs', 'a/b/c.rs') && !glob('a/b.rs', 'a/bxrs'));
  check('risk: every high glob', ['crates/core/src/a/b.rs', 'crates/solver/src/lm.rs', 'crates/imgproc/src/pyramid.rs', 'crates/imgproc/src/pyramid/pyr.rs', 'crates/io/src/avx2.rs', 'crates/io/src/matcher_cuda.rs', 'configs/a.ron'].every(f => risky(f)));
  check('risk: exemptions', ['crates/core/src/tests/a.rs', 'crates/core/src/tests.rs', 'crates/core/src/map_tests.rs', 'crates/core/src/bench.rs', 'crates/core/benches/a.rs', 'examples/cuda.rs', 'crates/core/src/README.md', LOW, 'crates/io/Cargo.toml'].every(f => !risky(f)));
  check('risk: a breaking changelog entry outranks the *.md exemption', risky('changelog.d/12.breaking.md') && !risky('changelog.d/12.fixed.md'));
  check('risk: a rename out of the core counts', risky({ filename: 'apps/track.rs', previous_filename: HIGH, patch: '+x' }));
  const core = (patch) => risky({ filename: HIGH, patch });
  check('comment-only patch is exempt', !core('@@ -1 +1 @@\n-// old\n+/// new\n+\n context();'));
  check('a comment that replaces code is not comment-only', core('@@ -1 +1 @@\n-check();\n+// gone'));
  check('comment-only fails closed on Python and on a missing patch', !onlyComments({ filename: 'a.py', patch: '+// x' }) && !onlyComments({ filename: 'a.rs' }));
  const io = (patch, extra) => risky({ filename: 'crates/io/src/png.rs', patch, ...extra });
  check('source patch: unsafe and target_feature', io('+    unsafe { p.read() }') && io('-#[target_feature(enable = "avx2")]') && !io('+let a = 1;') && !io(' unsafe { context }') && !io('+// unsafe in prose\n+let a = 1;'));
  check('source patch: a public item removed or changed', io('-pub fn f() {}\n+fn f() {}') && io('-pub fn f(a: u8) {}\n+pub fn f(a: u16) {}') && !io('-pub fn f() {}\n+    pub fn f() {}') && !io('-pub(crate) fn f() {}') && !io('+pub fn g() {}'));
  check('source patch missing or cut short: high', io(undefined) && io('+a', { additions: 900 }) && !io('+a', { additions: 1 }) && !risky({ filename: LOW }));
  check('an incomplete file list: high', risky(LOW, 2));
}

// risk:high ownership: the script takes back only a label its own account added last.
{
  const by = (login) => ({ event: 'labeled', actor: { login }, label: { name: RISK } });
  const cases = [['bot added', [by(BOT)], false], ['a person added', [by('edgarriba')], true], ['a person added it again', [by(BOT), by('edgarriba')], true], ['bot added it again', [by('edgarriba'), by(BOT)], false], ['no event', [], true]];
  for (const [name, events, kept] of cases) {
    const w = world();
    addPr(w, 1, 'alice', { labels: [RISK], events });
    const r = await run(w);
    check(`risk:high on a low-risk PR, ${name}: ${kept ? 'kept, ranked high' : 'removed'}`, labels(w, 1).includes(RISK) === kept && section(r.board, kept ? 'High-risk pull requests ready' : 'Quick merges').includes('- #1 '), w.writes.join());
  }
}

// Fails closed: an empty core or check list, or an unreadable gate run, stops before any write.
{
  const w = world();
  addPr(w, 1, 'alice');
  check('empty core list throws', await throws(async () => coreFromGate('  const CORE = [];'), /no core maintainers/) && await throws(async () => coreFromGate('x'), /no core maintainers/));
  check('core list from the real gate', coreFromGate(GATE_YAML).includes('edgarriba'));
  w.rules = [];
  check('no required checks throws, 0 writes', await throws(() => run(w), /no required checks/) && w.writes.length === 0);
  w.classic = REQUIRED;
  check('classic protection alone is enough', (await run(w, { live: false }).catch(e => ({ log: [e.message] }))).log.some(l => l.startsWith('#1 @alice: ready')));
  w.rules = ['Rustfmt']; w.classic = ['Docs'];
  check('both sources are combined', (await run(w, { live: false })).log.some(l => l.includes('required check Docs: missing')));
  check('a gate count that differs from its lines throws', await throws(() => triage({ github: mock(w), context: context(), core: coreMock(), gateYaml: GATE_YAML.replace('${report.close.length} pull requests', '${report.close.length + 1} pull requests'), config: CONFIG, live: true, now: NOW }), /assignment dry run/) && w.writes.length === 0);
  for (const high of [[], undefined]) check(`no risk globs (${high && 'empty'}) throws, 0 writes`, await throws(() => run(w, { config: { ...CONFIG, risk: { ...CONFIG.risk, high } } }), /no risk globs/) && w.writes.length === 0);
  const broken = { ...mock(w), paginate: async () => { throw err(502); } };
  check('a failed read stops the run', await throws(() => triage({ github: broken, context: context(), core: coreMock(), gateYaml: GATE_YAML, config: CONFIG, live: true, now: NOW }), /502/) && w.writes.length === 0);
  check('an unreadable gate run throws', await throws(() => triage({ github: mock(w), context: context(), core: coreMock(), gateYaml: GATE_YAML.replace("'Would' : 'Did'", "'Might' : 'Did'"), config: CONFIG, live: true, now: NOW }), /assignment dry run/) && w.writes.length === 0);
}

// Pending and unknown states never reach the quick section; a held run waits on a maintainer.
{
  const w = world();
  addPr(w, 1, 'alice');
  addPr(w, 2, 'bob');
  addPr(w, 3, 'carol');
  addPr(w, 4, 'dave');
  addPr(w, 5, 'erin');
  w.prs[2].mergeable = null;
  w.checks.sha3 = [{ id: 1, name: 'Build', status: 'in_progress' }];
  w.checks.sha4 = []; w.waiting.sha4 = true;
  w.checks.sha5 = [{ id: 2, name: 'Triage', status: 'in_progress', details_url: 'https://github.com/o/r/actions/runs/77/job/1' }];
  const r = await run(w, { ctx: context({ runId: 77 }) });
  const low = section(r.board, 'Other low-risk');
  check('quick: only the complete one', section(r.board, 'Quick merges (1)').includes('- #1 '), r.board);
  check('unknown mergeability and running checks: not quick, and said so', low.includes('mergeability unknown') && low.includes('Rustfmt: pending'), low);
  check('runs held for approval: a maintainer acts', labels(w, 4).join() === MAINTAINER && section(r.board, 'Needs a maintainer action').includes('- #4 '), r.board);
  const twice = (first, second) => [{ id: first[0], conclusion: first[1] }, { id: second[0], conclusion: second[1] }].map(c => ({ ...c, name: 'Rustfmt', status: 'completed' }));
  for (const [name, runs, turn] of [['newest passed', twice([900, 'success'], [100, 'failure']), MAINTAINER], ['newest passed, listed last', twice([100, 'failure'], [900, 'success']), MAINTAINER], ['newest failed', twice([900, 'failure'], [100, 'success']), AUTHOR]]) {
    const v = world();
    addPr(v, 1, 'alice');
    v.checks.sha1 = [...v.checks.sha1.filter(c => c.name !== 'Rustfmt'), ...runs];
    await run(v);
    check(`two runs of one check, ${name}: ${turn}`, labels(v, 1).join() === turn, labels(v, 1));
  }
  check('this workflow\'s own run does not hide a missing check', labels(w, 5).join() === AUTHOR, r.log.join('\n'));
}

// The agent review limit: a maintainer's turn at three agent change requests, until a core review by hand.
{
  const agent = { author: { login: 'edgarriba' }, state: 'CHANGES_REQUESTED', body: 'Fix it.\n\n*Posted on behalf of @edgarriba by Agent (model).*' };
  const human = { author: { login: 'ducha-aiki' }, state: 'COMMENTED', body: 'Looked at it; carry on.' };
  const reply = { author: { login: 'edgarriba' }, state: 'COMMENTED', body: '' };
  const cases = [['two', [agent, agent], AUTHOR], ['three', [agent, agent, agent], MAINTAINER], ['three, then a core review by hand', [agent, agent, agent, human], AUTHOR], ['three, then a thread reply', [agent, agent, agent, reply], MAINTAINER], ['three, then an outside review', [agent, agent, agent, { ...human, author: { login: 'bob' } }], MAINTAINER]];
  for (const [name, reviews, turn] of cases) {
    const w = world();
    addPr(w, 1, 'alice', { reviews, decision: 'CHANGES_REQUESTED' });
    const r = await run(w);
    const listed = section(r.board, 'Needs a maintainer action').includes('agent review limit reached');
    check(`agent reviews, ${name}: ${turn}`, labels(w, 1).join() === turn && listed === (turn === MAINTAINER), r.board);
  }
  const pages = (older, reviews) => {
    const w = world();
    addPr(w, 1, 'alice', { reviews, decision: 'CHANGES_REQUESTED' });
    w.older[1] = older;
    return w;
  };
  const replies = Array(100).fill(reply);
  for (const [name, w, turn] of [
    ['one on each of three pages', pages([[...replies, agent], [agent]], [...replies, agent]), MAINTAINER],
    ['three on an older page', pages([[agent, agent, agent]], replies), MAINTAINER],
    ['three on an older page, then a core review by hand', pages([[agent, agent, agent, human]], replies), AUTHOR],
    ['a core review by hand on an older page, then three', pages([[human]], [agent, agent, agent]), MAINTAINER],
  ]) {
    await run(w);
    check(`agent reviews over 100 reviews, ${name}: ${turn}`, labels(w, 1).join() === turn, labels(w, 1));
  }
  check('a quoted agent line is not an agent review', !agentLimitReached(Array(3).fill({ ...agent, body: '> Posted on behalf of @x' }), 3, () => false));
}

// A change request the author has answered is a maintainer's turn again, and never a ready merge.
{
  const ask = { author: { login: 'edgarriba' }, state: 'CHANGES_REQUESTED', submittedAt: '2026-12-05T00:00:00Z', body: '' };
  const rabbit = { ...ask, author: { login: 'coderabbitai' } };
  const again = (who, date) => [{ event: 'review_requested', created_at: date, actor: { login: 'alice' }, requested_reviewer: who && { login: who } }];
  const BEFORE = '2026-12-04T00:00:00Z', AFTER = '2026-12-06T00:00:00Z';
  const cases = [
    ['head older', { reviews: [ask], activity: BEFORE }, AUTHOR],
    ['head newer', { reviews: [ask], activity: AFTER }, MAINTAINER],
    ['head newer, a thread open', { reviews: [ask], activity: AFTER, unresolved: 1 }, AUTHOR],
    ['head newer, another change request after it', { reviews: [ask, { ...ask, submittedAt: RECENT }], activity: AFTER }, AUTHOR],
    ['head newer, a red check', { reviews: [ask], activity: AFTER, red: 'Rustfmt' }, AUTHOR],
    ['review asked again', { reviews: [ask], activity: BEFORE, events: again('edgarriba', AFTER) }, MAINTAINER],
    ['review asked again before the change request', { reviews: [ask], activity: BEFORE, events: again('edgarriba', BEFORE) }, AUTHOR],
    ['review asked from someone else', { reviews: [ask], activity: BEFORE, events: [...again('bob', AFTER), ...again(null, AFTER)] }, AUTHOR],
    ['review asked again from an earlier reviewer only', { reviews: [{ ...ask, author: { login: 'ducha-aiki' }, submittedAt: BEFORE }, ask], activity: BEFORE, events: again('ducha-aiki', AFTER) }, AUTHOR],
    ['the change request is not in the list', { reviews: [], activity: AFTER }, AUTHOR],
    ['only main merged since', { reviews: [ask], commits: [{ date: BEFORE }, { date: AFTER, merge: true }] }, AUTHOR],
    ['main merged after a fix', { reviews: [ask], commits: [{ date: BEFORE }, { date: AFTER }, { date: AFTER, merge: true }] }, MAINTAINER],
    ['every commit a merge', { reviews: [ask], commits: [{ date: AFTER, merge: true }, { date: AFTER, merge: true }] }, AUTHOR],
    ['a fix dated before it, placed after the reviewed commit', { reviews: [{ ...ask, commit: { oid: 'c0' } }], commits: [{ date: BEFORE }, { date: BEFORE }] }, MAINTAINER],
    ['a merge placed after the reviewed commit', { reviews: [{ ...ask, commit: { oid: 'c0' } }], commits: [{ date: BEFORE }, { date: BEFORE, merge: true }] }, AUTHOR],
    ['the reviewed commit is the last', { reviews: [{ ...ask, commit: { oid: 'c1' } }], commits: [{ date: BEFORE }, { date: BEFORE }] }, AUTHOR],
    ['the reviewed commit was rewritten away', { reviews: [{ ...ask, commit: { oid: 'gone' } }], commits: [{ date: BEFORE }, { date: BEFORE }] }, AUTHOR],
    ['CodeRabbit, head older', { reviews: [rabbit], activity: BEFORE, decision: null }, AUTHOR],
    ['CodeRabbit, head newer', { reviews: [rabbit], activity: AFTER, decision: null }, MAINTAINER],
  ];
  for (const [name, opts, turn] of cases) {
    const w = world();
    addPr(w, 1, 'alice', { decision: 'CHANGES_REQUESTED', labels: ['ready-to-merge'], ...opts });
    const { board } = await run(w);
    const low = section(board, 'Other low-risk');
    check(`change request, ${name}: ${turn}`, labels(w, 1).join() === turn && (turn === AUTHOR || (/- #1 .*, re-review$/m.test(low) && !low.includes('ready to merge') && section(board, 'Quick merges').includes('none'))), board);
  }
  const w = world();
  addPr(w, 1, 'alice', { reviews: [rabbit], activity: BEFORE });
  const t = world();
  addPr(t, 1, 'alice', { decision: 'CHANGES_REQUESTED', reviews: [ask], activity: AFTER, unresolved: 1 });
  check('newer commits with a thread open: the change request stays listed', (await run(t)).log.some(l => l.includes('(open change request; 1 unresolved')));
  const logOf = async (opts, change = () => {}) => {
    const v = world();
    addPr(v, 1, 'alice', { decision: 'CHANGES_REQUESTED', activity: AFTER, ...opts });
    change(v);
    return (await run(v)).log.find(l => l.startsWith('#1 '));
  };
  const many = await logOf({ reviews: [ask] }, v => { v.manyThreads[1] = true; });
  check('over 100 threads: nothing is settled, the change request stays listed', many.includes('(open change request; over 100 review threads)'), many);
  const LATE = '2026-12-07T00:00:00Z';
  // The blocked list shows "re-review" whoever has the turn, so it tells one answer from two.
  const blockedBoard = async (opts) => {
    const v = world();
    addPr(v, 1, 'alice', { decision: 'CHANGES_REQUESTED', labels: ['status:blocked'], ...opts });
    return (await run(v)).board;
  };
  const two = [rabbit, { ...ask, submittedAt: LATE }];
  for (const [name, opts, text] of [
    ['only CodeRabbit\'s answered', { reviews: two, activity: AFTER }, 'Blocked (1): #1\n'],
    ['only the person\'s answered', { reviews: two, activity: BEFORE, events: again('edgarriba', '2026-12-08T00:00:00Z') }, 'Blocked (1): #1\n'],
    ['both answered', { reviews: two, activity: '2026-12-08T00:00:00Z' }, 'Blocked (1): #1 (re-review)\n'],
  ]) {
    const board = await blockedBoard(opts);
    check(`two change requests, ${name}`, `${board}\n`.includes(text), board);
  }
  const own = await logOf({ reviews: [rabbit, { ...ask, submittedAt: LATE }] });
  check('CodeRabbit\'s request is answered on its own dates', own.includes('open change request') && !own.includes('CodeRabbit requested changes'), own);
  check('no commits read: not answered', !answered([ask], [], []));
  check('an open CodeRabbit change request is named', (await run(w)).log.some(l => l.includes('CodeRabbit requested changes')));
  const b = world();
  addPr(b, 1, 'alice', { decision: 'CHANGES_REQUESTED', reviews: [ask], activity: AFTER, labels: ['status:blocked'] });
  check('blocked and answered: re-review shown', (await run(b)).board.includes('Blocked (1): #1 (re-review)'));
  const p = world();
  addPr(p, 1, 'alice', { labels: ['ready-to-merge'] });
  p.head[1] = 'pushed-after-the-list';
  check('a push after the list: the old checks do not count', !(await run(p)).board.includes('ready to merge') && labels(p, 1).includes(AUTHOR));
}

// Rules that keep a pull request away from a maintainer, one case each.
{
  const w = world();
  addPr(w, 1, 'alice', { files: ['.github/workflows/pr-gates.yml'] });
  addPr(w, 2, 'bob', { mergeable: false });
  addPr(w, 3, 'carol');
  addPr(w, 4, 'dave', { base: 'release' });
  addPr(w, 5, 'erin', { files: [HIGH], mergeable: false });
  w.manyThreads[3] = true;
  w.checks.sha5 = []; w.waiting.sha5 = true;
  const r = await run(w, { config: COMMENTS });
  const says = (n, text) => r.log.some(l => l.startsWith(`#${n} `) && l.includes(text));
  check('gate files: the golden row is marked untrusted', comment(w, 1).body.includes('| Golden (default output) | identical | not trusted: the PR edits gate files |'), comment(w, 1).body);
  check('merge conflict: the author\'s turn', labels(w, 2).join() === AUTHOR && says(2, 'merge conflict'), r.log.join('\n'));
  check('over 100 threads: the author\'s turn', labels(w, 3).join() === AUTHOR && says(3, 'over 100 review threads'), r.log.join('\n'));
  check('another base branch: blocked', says(4, 'blocked, ') && /Blocked \(1\): #4/.test(r.board), r.log.join('\n'));
  check('waiting on the author: held runs are shown too', /- #5 .*merge conflict; a workflow run awaits/.test(section(r.board, 'High-risk pull requests waiting')), r.board);
}

// A file moved out of a gate path is still a gate edit.
{
  const w = world();
  addPr(w, 1, 'alice', { files: [{ filename: 'docs/old.yml', previous_filename: '.github/workflows/pr-gates.yml', patch: '@@ -1 +1 @@\n+x' }] });
  check('renamed out of a gate path: a maintainer acts', section((await run(w)).board, 'Needs a maintainer action').includes('- #1 '));
}

// Any sign of life from the author keeps a pull request from going stale.
{
  const w = world();
  const said = (login) => [{ id: 1, user: { login }, created_at: RECENT, body: 'Working on it.' }];
  for (const n of [1, 2, 3]) addPr(w, n, `u${n}`, { red: 'Rustfmt', activity: OLD });
  w.comments[1] = said('U1');
  w.comments[2] = said('edgarriba');
  const { board } = await run(w);
  check('stale: only the author\'s own comment counts', /Stale, no author activity for 30 days \(2\): #2 #3/.test(board), board);
}

// Anyone can write the board's marker in an issue; only the bot's own issue is the board.
{
  const w = world();
  addPr(w, 1, 'alice');
  addIssue(w, 60, { by: 'mallory', title: 'Fake board' });
  w.issues[60].body = `${BOARD_MARK} pwned`;
  const { board } = await run(w).catch(e => ({ board: e.message }));
  check('a marked issue by someone else is not the board', w.writes.includes('create issue Maintainer inbox') && !w.writes.some(x => x.includes('#60')) && section(board, 'Untriaged issues').includes('- #60 '), w.writes);
}

// The gate's dry run gets a client that refuses every write.
{
  const w = world();
  const ro = readOnly(mock(w));
  const refused = (fn) => throws(async () => fn(), /read-only/);
  check('read-only: REST, GraphQL and raw writes refused, reads pass', await refused(() => ro.rest.issues.createComment({ issue_number: 1, body: 'x' })) && await refused(() => ro.graphql('mutation{x}')) && await refused(() => ro.request('POST /x')) && Array.isArray((await ro.rest.issues.listForRepo({})).data) && w.writes.length === 0);
  const writer = 'jobs:\n  a:\n    steps:\n      - with:\n          script: |\n            await github.rest.issues.addLabels({ issue_number: 1, labels: ["x"] });\n';
  addPr(w, 1, 'alice');
  check('read-only: a gate that writes is stopped', await throws(() => assignmentProblems(mock(w), context(), writer), /read-only: addLabels/) && w.writes.length === 0, w.writes);
}

// Too little of the hourly budget left: nothing read, nothing written, and the summary says so.
{
  const w = world();
  addPr(w, 1, 'alice');
  for (const remaining of [299, undefined]) {
    w.remaining = remaining;
    const github = { ...mock(w), paginate: async () => { throw new Error('read'); } }, core = coreMock();
    const r = await triage({ github, context: context(), core, gateYaml: GATE_YAML, config: CONFIG, live: true, now: NOW }).catch(e => ({ writes: e.message }));
    check(`budget ${remaining}: skipped cleanly`, r.writes === 0 && w.writes.length === 0 && core.summary.text.includes('skipped') && core.summary.text.includes('300 needed'), core.summary.text);
  }
  w.remaining = 300;
  check('budget at the minimum: runs', (await run(w)).writes > 0);
}

// Board order, cap, dependencies and golden ranking.
{
  const w = world();
  for (let n = 1; n <= 17; n++) addPr(w, n, `u${n}`, { additions: 100 - n });
  addPr(w, 20, 'big', { additions: 500 });
  addPr(w, 21, 'deps', { files: ['crates/io/Cargo.toml'] });
  addPr(w, 22, 'allowed', { files: [HIGH], golden: 'changed-allowed' });
  addPr(w, 23, 'same', { files: [HIGH], labels: ['ready-to-merge'] });
  addPr(w, 24, 'late', { files: [HIGH], unresolved: 1, labels: ['ready-to-merge'] });
  const { board } = await run(w);
  const titles = [...board.matchAll(/^### ([^(\n]+)/gm)].map(m => m[1].trim());
  check('board: section order', titles.join('|') === 'Quick merges|Other low-risk pull requests|High-risk pull requests ready for review|Needs a maintainer action|Assignment requests|Untriaged issues|Lapsed assignments|Label conflicts|High-risk pull requests waiting on their author|Not waiting on a maintainer', titles.join('|'));
  const quick = section(board, 'Quick merges');
  check('quick: smallest first, 15 lines, then a link', quick.startsWith(' (17)') && quick.indexOf('#17 ') < quick.indexOf('#16 ') && (quick.match(/^- #/gm) || []).length === 15 && /- \[\+2 more\]\(https:/.test(quick), quick);
  const low = section(board, 'Other low-risk');
  check('too large or a dependency change: not quick', low.includes('- #20 ') && /- #21 .*changes dependencies/.test(low), low);
  const high = section(board, 'High-risk pull requests ready');
  check('high risk: golden identical first', high.indexOf('- #23 ') < high.indexOf('- #22 ') && high.includes('golden identical') && high.includes('golden changed-allowed'), high);
  check('ready-to-merge shown, and ignored with an open thread', /- #23 .*\*\*ready to merge\*\*/.test(high) && /- #24 (?!.*ready to merge)/.test(section(board, 'High-risk pull requests waiting')), board);
}

// Issue sections.
{
  const w = world();
  addPr(w, 1, 'alice', { body: 'Closes #501, part of #43' });
  addIssue(w, 30, { labels: ['assignment:requested', RISK], asked: '2026-12-05T00:00:00Z' });
  addIssue(w, 31, { labels: ['assignment:requested'], asked: '2026-12-01T00:00:00Z' });
  addIssue(w, 32, { labels: ['triage'] });
  addIssue(w, 33, { by: 'someone' });
  addIssue(w, 34, { by: 'someone', labels: ['bug'] });
  addIssue(w, 40, { to: ['bob'], assigned: OLD });
  addIssue(w, 41, { to: ['bob'], assigned: RECENT });
  addIssue(w, 42, { to: ['ducha-aiki'], assigned: OLD });
  addIssue(w, 43, { to: ['alice'], assigned: OLD });
  addIssue(w, 44, { to: ['carol'] });
  addIssue(w, 45, { to: ['carol'], created: RECENT });
  addIssue(w, 50, { labels: [RISK, 'help wanted'] });
  addIssue(w, 51, { labels: ['good first issue', 'agent-ready'] });
  addIssue(w, 52, { labels: ['status:ready', 'status:blocked'] });
  addIssue(w, 53, { labels: ['help wanted', 'agent-ready', 'status:ready'] });
  const { board } = await run(w);
  const of = (title) => [...section(board, title).matchAll(/^- #(\d+)/gm)].map(m => m[1]).join();
  check('requests: oldest ask first, high risk marked', of('Assignment requests') === '31,30' && /- #30 .*hand-assign only/.test(board) && !/- #31 .*hand-assign only/.test(board), board);
  check('untriaged: the label, or an outside issue with no label', of('Untriaged issues') === '32,33', of('Untriaged issues'));
  check('lapsed: outside, over 7 days, no linking PR; an unknown date is shown', of('Lapsed assignments') === '44,40' && /- #40 .*\(bob\): assigned 2026-10-01/.test(board), section(board, 'Lapsed assignments'));
  check('conflicts: risk with an open label, agent-ready with good first issue, two statuses', of('Label conflicts') === '50,51,52', section(board, 'Label conflicts'));
  const again = await run(w);
  check('second run with issues: 0 writes', again.writes === 0 && w.writes.length === 0, w.writes);
}

// Requests are counted, and a list read twice is fetched once.
{
  const w = world();
  addPr(w, 1, 'alice');
  const github = mock(w), calls = [];
  const paginate = github.paginate;
  github.paginate = (fn, params) => { calls.push(`${Object.keys(params)}${params.issue_number || ''}${fn}`); w.onRequest({ url: '/x' }); return paginate(fn, params); };
  const graphql = github.graphql;
  github.graphql = (q, v) => { w.onRequest({ url: 'https://api.github.com/graphql' }); return graphql(q, v); };
  const r = await triage({ github, context: context(), core: coreMock(), gateYaml: GATE_YAML, config: CONFIG, live: false, now: NOW });
  check('requests counted', r.requests.rest === calls.length && r.requests.graphql === 1, JSON.stringify(r.requests));
  check('no list is fetched twice', new Set(calls).size === calls.length, calls.join('\n'));
}

// This repository's config: the limits are set, the patterns compile, and every alternative of
// every risk glob still names a tracked file, so a renamed module cannot drop out unnoticed.
{
  const config = JSON.parse(fs.readFileSync(new URL('../triage.config.json', import.meta.url), 'utf8'));
  const tracked = execFileSync('git', ['ls-files', ':/'], { cwd: new URL('../..', import.meta.url), maxBuffer: 1 << 28 }).toString().trim().split('\n');
  const expand = (g) => { const m = g.match(/^(.*?)\{([^}]*)\}(.*)$/); return m ? m[2].split(',').flatMap(x => expand(m[1] + x + m[3])) : [g]; };
  const dead = config.risk.high.flatMap(expand).filter(g => !tracked.some(f => globToRegExp(g).test(f)));
  check('config: every risk glob matches a tracked file', dead.length === 0, dead.join());
  check('config: limits are numbers, comments off', ['sectionCap', 'quickLines', 'lapseDays', 'staleDays', 'agentReviewLimit', 'minRemaining'].every(k => config[k] > 0) && config.comment === false);
  check('config: patterns compile', [...(config.risk.touched || []), ...(config.risk.removed || [])].every(p => new RegExp(p)));
}

if (failures) {
  console.log(`${failures} failed`);
  process.exit(1);
}
console.log('all passed');
