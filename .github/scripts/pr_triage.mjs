// Maintainer inbox: labels each open pull request by whose turn it is and by risk, and keeps one
// board issue, recomputed from the live state on every run (stateless). Called by
// .github/workflows/pr-triage.yml through actions/github-script; never runs pull request code.
// Text from pull requests (titles, file names, patches, check annotations) is data: titles are
// escaped, patches only pattern-matched, annotations parsed as strict JSON, and none is run.
// This file is identical in kornia-rs and kornia-slam; differences live in triage.config.json.
// Test: node .github/scripts/test_pr_triage.mjs

export const AUTHOR = 'waiting:author';
export const MAINTAINER = 'waiting:maintainer';
export const PROGRESS = 'status:in-progress';
export const RISK = 'risk:high';
const TURNS = [AUTHOR, MAINTAINER, PROGRESS];
const READY = 'ready-to-merge';
const REVIEW_AGAIN = 're-review';
const REQUESTED = 'assignment:requested';
const UNTRIAGED = 'triage';
const OPEN_LABELS = ['help wanted', 'good first issue'];
export const MARK = '<!-- pr-triage -->';
export const BOARD_MARK = '<!-- pr-triage-board -->';
export const BOARD_TITLE = 'Maintainer inbox';
const BOT = 'github-actions[bot]';
const CODERABBIT = 'coderabbitai';
const DAY = 24 * 3600 * 1000;
const GOLDEN_VERDICTS = ['identical', 'changed', 'changed-allowed', 'unstable', 'invalid', 'skipped'];
const GOLDEN_ROWS = ['identical', 'changed', 'unstable', 'error'];
const BENCH_VERDICTS = ['no-benches', 'no-benches-in-base', 'skipped', 'ok', 'inconclusive', 'regress'];

const same = (a, b) => String(a).toLowerCase() === String(b).toLowerCase();

// `**/` any directories, `**` anything, `*` within one path segment, `{a,b}` alternatives.
export function globToRegExp(glob) {
  const token = (t) => ({ '**/': '(?:.*/)?', '**': '.*', '*': '[^/]*', '{': '(?:', '}': ')', ',': '|' })[t] ?? t.replace(/[.+?^$()|[\]\\]/g, '\\$&');
  return new RegExp(`^${glob.replace(/\*\*\/|\*\*|[\s\S]/g, token)}$`);
}
const matcher = (globs = []) => {
  const all = globs.map(g => [g, globToRegExp(g)]);
  return (file) => all.find(([, re]) => re.test(file))?.[0];
};

const COMMENT_LINE = /^[+-]\s*(?:\/\/.*)?$/;
const changedLines = (f) => f.patch.split('\n').filter(l => /^[+-]/.test(l));
// GitHub omits the patch of a large file; a short one is as unreadable as a missing one.
const readable = (f) => typeof f.patch === 'string'
  && (f.additions === undefined || changedLines(f).filter(l => l[0] === '+').length === f.additions);
// Every changed line is blank or a `//` comment. Fails closed on Python and on an unreadable patch.
export function onlyComments(f) {
  if (/\.py$/i.test(f.filename) || !readable(f)) return false;
  const changed = changedLines(f);
  return changed.length > 0 && changed.every(l => COMMENT_LINE.test(l));
}

// Why a pull request is delicate; empty when it is not. Reasons name our globs and patterns, never
// the pull request's own file names.
export function riskReasons(files, changedFiles, risk) {
  const always = matcher(risk.always), high = matcher(risk.high), exempt = matcher(risk.exempt), source = matcher(risk.source);
  const touched = (risk.touched || []).map(p => new RegExp(p)), removed = (risk.removed || []).map(p => new RegExp(p));
  const out = new Set();
  if (files.length < changedFiles) out.add('not every changed file could be read');
  for (const f of files) {
    // A rename counts under both names, so moving a file out of the core does not hide it.
    const names = [f.filename, f.previous_filename].filter(Boolean);
    for (const name of names) if (always(name)) out.add(`\`${always(name)}\``);
    const live = names.filter(name => !exempt(name));
    if (!live.length || onlyComments(f)) continue;
    for (const name of live) if (high(name)) out.add(`\`${high(name)}\``);
    if (!live.some(source)) continue;
    if (!readable(f)) { out.add('a source patch could not be read'); continue; }
    const code = changedLines(f).filter(l => !COMMENT_LINE.test(l));
    for (const re of touched) if (code.some(l => re.test(l.slice(1)))) out.add(`changes \`${re.source}\``);
    // Single lines only: a change inside a signature that spans several lines is not seen.
    // A line that comes back unchanged elsewhere in the file was moved, not removed.
    const added = new Set(code.filter(l => l[0] === '+').map(l => l.slice(1).trim()));
    const gone = code.filter(l => l[0] === '-').map(l => l.slice(1).trim()).filter(l => !added.has(l));
    if (removed.some(re => gone.some(l => re.test(l)))) out.add('removes or changes a public item');
  }
  return [...out];
}

// The core maintainers, from the issue-assignment gate so the two never disagree.
export function coreFromGate(yaml) {
  const list = yaml.match(/^\s*const CORE = \[([^\]]*)\];/m);
  const core = list ? [...list[1].matchAll(/['"]([\w-]+)['"]/g)].map(m => m[1]) : [];
  if (!core.length) throw new Error('no core maintainers in the issue-assignment gate');
  return core;
}

// Required checks from the rulesets and from classic branch protection; a repository may use either.
export async function requiredChecks(github, owner, repo, branch) {
  const { data: rules } = await github.request('GET /repos/{owner}/{repo}/rules/branches/{branch}', { owner, repo, branch, per_page: 100 });
  const { data: info } = await github.request('GET /repos/{owner}/{repo}/branches/{branch}', { owner, repo, branch });
  const names = [
    ...rules.filter(r => r.type === 'required_status_checks').flatMap(r => r.parameters.required_status_checks.map(c => c.context)),
    ...(info.protection?.required_status_checks?.contexts || []),
  ];
  if (!names.length) throw new Error(`no required checks found for ${branch}`);
  return [...new Set(names)];
}

// Answers a repeated paginated read from memory: the gate's dry run and this script read the same
// lists, and the Actions token allows about 1000 REST requests an hour per repository.
export function remembering(github) {
  const seen = new Map();
  const paginate = (fn, params) => {
    if (!seen.has(fn)) seen.set(fn, new Map());
    const calls = seen.get(fn), key = JSON.stringify(params);
    if (!calls.has(key)) calls.set(key, github.paginate(fn, params));
    return calls.get(key);
  };
  return new Proxy(github, { get: (t, name) => (name === 'paginate' ? paginate : t[name]) });
}

// The issue-assignment gate's script: block, run as its own dispatch dry run. Reused as is so the
// two never disagree; a github proxy throws on any write in case the gate's dry run ever writes.
export function extractScript(yaml) {
  const lines = yaml.split('\n');
  const start = lines.findIndex(l => /^\s+script: \|\s*$/.test(l));
  if (start < 0) throw new Error('no script: block');
  const indent = lines[start + 1].match(/^\s*/)[0].length;
  const body = [];
  for (const l of lines.slice(start + 1)) {
    if (l.trim() !== '' && l.match(/^\s*/)[0].length < indent) break;
    body.push(l.slice(indent));
  }
  return body.join('\n');
}

const WRITE = /^(create|update|delete|add|remove|set|lock|unlock|merge|replace|request|dismiss|submit|pin|unpin|transfer)/;
export function readOnly(github) {
  const ns = (target) => new Proxy(target, {
    get: (t, name) => (typeof name === 'string' && WRITE.test(name) && typeof t[name] === 'function')
      ? () => { throw new Error(`read-only: ${name}`); }
      : t[name],
  });
  const rest = new Proxy(github.rest, { get: (t, name) => ns(t[name]) });
  return new Proxy(github, {
    get: (t, name) => {
      if (name === 'rest') return rest;
      if (name === 'graphql') return (q, v) => { if (/^\s*mutation/.test(q)) throw new Error('read-only: mutation'); return t.graphql(q, v); };
      if (name === 'request') return (route, p) => { if (!/^GET /.test(route)) throw new Error(`read-only: ${route}`); return t.request(route, p); };
      return t[name];
    },
  });
}

// `- #N @user reason` lines of the gate's dry-run summary: pull requests it would close.
export async function assignmentProblems(github, context, gateYaml) {
  const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
  const run = new AsyncFunction('github', 'context', 'core', extractScript(gateYaml));
  let summary = '';
  const quiet = () => {};
  const core = {
    info: quiet, notice: quiet, warning: quiet, debug: quiet, setFailed: quiet,
    summary: { addRaw(t) { summary += t; return this; }, async write() { return this; } },
  };
  const ctx = { eventName: 'workflow_dispatch', repo: context.repo, payload: { inputs: { dry_run: 'true' }, sender: { login: BOT } } };
  await run(readOnly(github), ctx, core);
  const out = new Map();
  const total = summary.match(/^Would close (\d+) pull requests/m);
  for (const m of summary.matchAll(/^- #(\d+) @(\S+) (.+)$/gm)) out.set(Number(m[1]), m[3]);
  if (!total || Number(total[1]) !== out.size) throw new Error('could not read the assignment dry run');
  return out;
}

// A check annotation as strict JSON with whitelisted enums and numbers; else null.
export function parseResult(message, kind) {
  let v;
  try { v = JSON.parse(message); } catch { return null; }
  if (!v || typeof v !== 'object' || Array.isArray(v)) return null;
  const num = (x) => x === null || x === undefined || (typeof x === 'number' && Number.isFinite(x));
  if (kind === 'golden') {
    if (v.schema !== 1 || !GOLDEN_VERDICTS.includes(v.verdict)) return null;
    if (!v.rows || typeof v.rows !== 'object' || Array.isArray(v.rows)) return null;
    const rows = {};
    for (const [k, s] of Object.entries(v.rows)) {
      if (!['vio', 'orb', 'ba'].includes(k) || !GOLDEN_ROWS.includes(s)) return null;
      rows[k] = s;
    }
    if (![v.first_diff_line, v.frame_ms_p50_base, v.frame_ms_p50_head].every(num)) return null;
    return { verdict: v.verdict, rows, first_diff_line: v.first_diff_line ?? null };
  }
  if (!BENCH_VERDICTS.includes(v.verdict)) return null;
  if (!num(v.worst_slowdown)) return null;
  return { verdict: v.verdict, worst_slowdown: v.worst_slowdown ?? null };
}

// Titles and logins are pull request text: no markup, no mentions, no links, bounded length.
export function escapeText(s, max = 80) {
  const t = String(s).replace(/[\r\n]+/g, ' ').replace(/@/g, '').replace(/[\\`*_[\]<>|#~!&]/g, (c) => '\\' + c)
    .replace(/:(?=\/\/)/g, '\\:').replace(/www\./gi, (m) => m.slice(0, 3) + '\\.');
  return t.length > max ? t.slice(0, max - 1) + '…' : t;
}

const REVIEWS = 'pageInfo{hasPreviousPage startCursor} nodes{author{login} state submittedAt body commit{oid}}';
const PR_QUERY = `query($o:String!,$r:String!,$n:Int!){repository(owner:$o,name:$r){pullRequest(number:$n){
  headRefOid additions deletions changedFiles mergeable reviewDecision
  reviewThreads(first:100){pageInfo{hasNextPage} nodes{isResolved}}
  reviews(last:100){${REVIEWS}}
  commits(last:100){nodes{commit{oid committedDate parents{totalCount}}}}}}}`;
const OLDER_REVIEWS = `query($o:String!,$r:String!,$n:Int!,$c:String!){repository(owner:$o,name:$r){pullRequest(number:$n){reviews(last:100,before:$c){${REVIEWS}}}}}`;

const AGENT_LINE = /^[\s*_]*(?:<sub>)?Posted on behalf of\b/im;
// The agent review limit: after `limit` change requests posted by agents a person takes over, until
// a core maintainer reviews by hand. A comment review without a body is only a thread reply, which
// agents also post under a maintainer's login, so it does not count as that review.
export function agentLimitReached(reviews, limit, isCore) {
  const byAgent = (r) => AGENT_LINE.test(r.body || '');
  const last = reviews.filter(r => r.state === 'CHANGES_REQUESTED' && byAgent(r))[limit - 1];
  return Boolean(last) && !reviews.slice(reviews.indexOf(last) + 1)
    .some(r => r.author && isCore(r.author.login) && !byAgent(r) && !(r.state === 'COMMENTED' && !r.body));
}

// Whether the author has answered the latest of these change requests: GitHub keeps the review
// decision until the reviewer acts. A new request to that reviewer counts, and so does a commit
// made after the review or placed after the reviewed one, which the reviewer has not seen even if
// its date is older. Merge commits do not count: merging the main branch answers nothing. A rebase
// does count, because it gives every commit a new date.
export function answered(requests, commits, events) {
  const last = requests.at(-1);
  if (!last) return false;
  const reviewed = commits.findIndex(c => c.oid === last.commit?.oid);
  return commits.some((c, k) => c.parents.totalCount < 2 && (c.committedDate > last.submittedAt || (reviewed >= 0 && k > reviewed)))
    || events.some(e => e.event === 'review_requested' && e.created_at > last.submittedAt
      && last.author && e.requested_reviewer && same(last.author.login, e.requested_reviewer.login));
}

// All reviews, oldest first: an old agent review still counts toward the agent review limit.
async function allReviews(github, vars, page) {
  const out = [...page.nodes];
  while (page.pageInfo.hasPreviousPage) {
    page = (await github.graphql(OLDER_REVIEWS, { ...vars, c: page.pageInfo.startCursor })).repository.pullRequest.reviews;
    out.unshift(...page.nodes);
  }
  return out;
}

async function gather(github, owner, repo, pr, ctx) {
  const { config } = ctx;
  const n = pr.number, login = pr.user.login;
  const read = (fn, params) => github.paginate(fn, { owner, repo, ...params, per_page: 100 });
  const vars = { o: owner, r: repo, n };
  const g = (await github.graphql(PR_QUERY, vars)).repository.pullRequest;
  const sha = g.headRefOid; // the listed head may be older than the files and reviews read here
  const files = await read(github.rest.pulls.listFiles, { pull_number: n });
  const runs = await read(github.rest.checks.listForRef, { ref: sha });
  const comments = await read(github.rest.issues.listComments, { issue_number: n });
  const events = await read(github.rest.issues.listEvents, { issue_number: n });
  const latest = new Map();
  for (const r of runs) {
    const prev = latest.get(r.name);
    if (!prev || r.id > prev.id) latest.set(r.name, r);
  }
  const missing = ctx.required.some(name => !latest.has(name));
  // Runs held for approval start no checks, so only a missing required check can mean one.
  const waiting = missing && (await github.rest.actions.listWorkflowRunsForRepo({ owner, repo, head_sha: sha, status: 'action_required', per_page: 1 })).data.total_count !== 0;
  const result = async (name, title, kind) => {
    const run = latest.get(name);
    if (!run) return { state: 'missing' };
    if (run.status !== 'completed') return { state: 'pending' };
    const notes = await read(github.rest.checks.listAnnotations, { check_run_id: run.id });
    const note = notes.find(a => a.title === title);
    return { state: run.conclusion, parsed: note ? parseResult(note.message, kind) : null };
  };
  if (config.comment && !ctx.merged.has(login)) {
    const { data } = await github.request('GET /search/issues', { q: `org:${owner} is:pr is:merged author:${login}`, per_page: 1 });
    ctx.merged.set(login, data.total_count);
  }
  const reviews = await allReviews(github, vars, g.reviews);
  const rabbits = reviews.filter(r => r.author?.login === CODERABBIT), rabbit = rabbits.at(-1);
  const commits = g.commits.nodes.map(c => c.commit);
  const asksChange = (r) => r.state === 'CHANGES_REQUESTED';
  const authorDates = [
    ...comments.filter(c => c.user && same(c.user.login, login)).map(c => c.created_at),
    ...reviews.filter(r => r.author && same(r.author.login, login)).map(r => r.submittedAt),
    commits.at(-1)?.committedDate,
    pr.created_at,
  ].filter(Boolean);
  const labelled = (name, kinds) => events.filter(e => e.label && e.label.name === name && kinds.includes(e.event)).pop();
  const lastDefaults = labelled(config.defaultsLabel, ['labeled', 'unlabeled']);
  return {
    pr, files, latest, comments, waiting,
    additions: g.additions, deletions: g.deletions, changedFiles: g.changedFiles, mergeable: g.mergeable,
    // This workflow's own run does not count: it is always in progress here.
    running: runs.some(r => r.status !== 'completed' && !(r.details_url || '').includes(`/runs/${ctx.runId}/`)),
    golden: config.goldenCheck ? await result(config.goldenCheck, 'golden-result', 'golden') : null,
    bench: config.benchCheck ? await result(config.benchCheck, 'bench-result', 'bench') : null,
    reviewDecision: g.reviewDecision,
    answered: answered(reviews.filter(asksChange), commits, events),
    unresolved: g.reviewThreads.nodes.filter(t => !t.isResolved).length,
    threadsUnread: g.reviewThreads.pageInfo.hasNextPage,
    merged: ctx.merged.get(login),
    rabbit: rabbit ? { state: rabbit.state, onHead: rabbit.commit?.oid === sha, answered: answered(rabbits.filter(asksChange), commits, events) } : null,
    agentLimit: agentLimitReached(reviews, config.agentReviewLimit, ctx.isCore),
    lastAuthor: authorDates.sort().pop(),
    defaultsDroppedByBot: lastDefaults?.event === 'unlabeled' && lastDefaults.actor?.login === BOT,
    riskByBot: labelled(RISK, ['labeled'])?.actor?.login === BOT,
  };
}

const verdict = (r) => (r.parsed ? r.parsed.verdict : ['missing', 'pending'].includes(r.state) ? r.state : 'unreadable');

// Whose turn one outside pull request is, its risk, and the rows of its comment. `pending` holds
// what nobody acts on but still keeps a pull request out of the quick merges.
export function classify(info, { config, required, assignment, now, mainBranch }) {
  const { pr } = info;
  const blocked = [], author = [], maintainer = [], pending = [], rows = [];
  const labels = pr.labels.map(l => l.name);
  const gate = matcher(config.gateFiles), dependency = matcher(config.dependencyFiles);
  if (labels.includes('status:blocked')) blocked.push('labelled `status:blocked`');
  if (pr.base.ref !== mainBranch) blocked.push(`base is \`${escapeText(pr.base.ref, 40)}\`, not \`${mainBranch}\``);
  if (assignment) blocked.push(`assignment: ${escapeText(assignment, 160)}`);
  const gates = info.files.filter(f => [f.filename, f.previous_filename].some(name => name && gate(name)));
  if (gates.length) maintainer.push(`edits gate files (${gates.length}): its own check results are not trusted`);
  if (info.agentLimit) maintainer.unshift('agent review limit reached');
  if (info.waiting) maintainer.push('a workflow run awaits a maintainer\'s approval');
  for (const name of required) {
    const run = info.latest.get(name);
    const state = !run ? (info.running ? 'pending' : 'missing') : run.status !== 'completed' ? 'pending' : run.conclusion;
    rows.push([name, state, 'required']);
    if (state === 'pending') pending.push(`${name}: pending`);
    else if (!['success', 'skipped', 'neutral'].includes(state) && !(state === 'missing' && info.waiting)) author.push(`required check ${name}: ${state}`);
  }
  const trusted = gates.length === 0;
  const golden = info.golden && verdict(info.golden);
  if (golden) {
    const line = info.golden.parsed?.first_diff_line;
    rows.push([config.goldenCheck, golden, !trusted ? 'not trusted: the PR edits gate files' : line ? `first differing pose: line ${line}` : '']);
    if (trusted && ['changed', 'invalid', 'unstable', 'unreadable'].includes(golden)) author.push(`golden: ${golden}`);
    if (['missing', 'pending'].includes(golden)) pending.push(`golden: ${golden}`);
  }
  if (info.bench) {
    rows.push([config.benchCheck, verdict(info.bench), !trusted ? 'not trusted: the PR edits gate files' : 'advisory']);
    if (trusted && verdict(info.bench) === 'regress') author.push('bench: regression');
  }
  if (info.mergeable === 'CONFLICTING') author.push('merge conflict');
  else if (info.mergeable !== 'MERGEABLE') pending.push('mergeability unknown');
  const settled = !info.threadsUnread && info.unresolved === 0;
  const requests = [
    info.reviewDecision === 'CHANGES_REQUESTED' && ['open change request', info.answered],
    info.rabbit?.state === 'CHANGES_REQUESTED' && ['CodeRabbit requested changes', info.rabbit.answered],
  ].filter(Boolean);
  for (const [text, done] of requests) if (!settled || !done) author.push(text);
  if (requests.length && settled && requests.every(([, done]) => done)) pending.unshift(REVIEW_AGAIN);
  if (info.threadsUnread) author.push('over 100 review threads');
  else if (info.unresolved > 0) author.push(`${info.unresolved} unresolved review threads`);
  rows.push(['CodeRabbit', info.rabbit ? info.rabbit.state.toLowerCase() : 'none', info.rabbit && !info.rabbit.onHead ? 'on an older commit' : '']);
  rows.push(['Size', `+${info.additions} -${info.deletions}`, `${info.changedFiles} files`]);
  rows.push(['Merged PRs in the org', String(info.merged), '']);

  const risk = riskReasons(info.files, info.changedFiles, config.risk);
  if (['changed', 'changed-allowed'].includes(golden)) risk.push(`golden: ${golden}`);
  const riskFound = risk.length > 0;
  if (!riskFound && labels.includes(RISK) && !info.riskByBot) risk.push('labelled by a person');

  const label = pr.draft ? PROGRESS : author.length && !info.agentLimit ? AUTHOR : MAINTAINER;
  const inactive = (now - Date.parse(info.lastAuthor)) / DAY >= config.staleDays;
  const state = pr.draft ? 'draft' : info.agentLimit ? 'maintainer' : blocked.length ? 'blocked'
    : author.length ? (inactive ? 'stale' : 'author') : maintainer.length ? 'maintainer' : 'ready';
  return {
    label, state, blocked, author, maintainer, pending, rows, risk, riskFound, golden,
    dependencies: info.files.some(f => dependency(f.filename)),
    size: info.additions + info.deletions,
    merge: state === 'ready' && !pending.length && labels.includes(READY),
  };
}

const NEXT = {
  ready: 'Next: a maintainer reviews this pull request.',
  maintainer: 'Next: a maintainer clears the items above.',
  draft: 'Next: the author marks it ready for review.',
  author: 'Next: the author fixes the items above.',
  stale: 'Next: the author fixes the items above; it has been quiet for a while.',
  blocked: 'Next: resolve the blocking items above first.',
};

export function commentBody(c, droppedDefaults) {
  const lines = [MARK, '### PR triage', '', '| check | result | detail |', '|---|---|---|'];
  for (const [a, b, d] of c.rows) lines.push(`| ${a} | ${b} | ${d} |`);
  lines.push('');
  for (const x of c.blocked) lines.push(`- Blocked: ${x}`);
  for (const x of c.maintainer) lines.push(`- Maintainer: ${x}`);
  for (const x of c.author) lines.push(`- Author: ${x}`);
  for (const x of c.risk) lines.push(`- High risk: ${x}`);
  if (c.risk.length) lines.push('- On high-risk work, AI-written code follows the model rule in AI_POLICY.md section 2.');
  if (droppedDefaults) lines.push('- The label that allows changed defaults was removed after a push by an account that is not a core maintainer; a core maintainer adds it again after checking the new commits.');
  lines.push('', `Label: \`${c.label}\`. ${NEXT[c.state]}`, '', '<sub>Recomputed by the PR triage workflow; this comment is edited in place.</sub>');
  return lines.join('\n');
}

const day = (date) => (date ? date.slice(0, 10) : 'an unknown date');
const byDate = (a, b) => (a.since || '').localeCompare(b.since || '') || a.number - b.number;

function conflicts(names) {
  const has = (l) => names.includes(l);
  const status = names.filter(l => l.startsWith('status:'));
  return [
    ...OPEN_LABELS.filter(l => has(RISK) && has(l)).map(l => `\`${RISK}\` and \`${l}\``),
    ...(has('good first issue') && has('agent-ready') ? ['`good first issue` and `agent-ready`'] : []),
    ...(status.length > 1 ? [`${status.length} status labels`] : []),
  ];
}

// The issue sections of the board: asks, untriaged, lapsed assignments and label conflicts.
export async function issueLists(github, { owner, repo, issues, pulls, isCore, config, now }) {
  const open = issues.map(i => ({ number: i.number, title: i.title, names: i.labels.map(l => l.name ?? l), user: i.user, created: i.created_at, assignees: i.assignees.map(a => a.login) }));
  // Any mention counts as a link: a missed lapse costs less than a wrong one.
  const linked = (i) => {
    const re = new RegExp(`(?:^|[^\\w/])#${i.number}\\b|\\b${owner}/${repo}(?:#|/issues/)${i.number}\\b`, 'i');
    return pulls.some(p => same(p.user.login, i.login) && re.test(p.body || ''));
  };
  const recent = (date) => now - Date.parse(date) <= config.lapseDays * DAY;
  // One REST read per issue: a batched GraphQL timeline query drops events without an error.
  const dated = async (list, pred) => {
    const out = [];
    for (const i of list) {
      const events = await github.paginate(github.rest.issues.listEvents, { owner, repo, issue_number: i.number, per_page: 100 });
      out.push({ ...i, since: events.filter(e => pred(e, i)).map(e => e.created_at).sort().pop() });
    }
    return out;
  };
  const asks = await dated(open.filter(i => i.names.includes(REQUESTED)), e => e.event === 'labeled' && e.label?.name === REQUESTED);
  const held = open.flatMap(i => i.assignees.filter(a => !isCore(a)).map(login => ({ ...i, login }))).filter(i => !recent(i.created) && !linked(i));
  const lapsed = await dated(held, (e, i) => e.event === 'assigned' && e.assignee && same(e.assignee.login, i.login));
  return {
    asks: asks.map(i => ({ ...i, note: `asked ${day(i.since)}${i.names.includes(RISK) ? ', **hand-assign only**' : ''}` })).sort(byDate),
    untriaged: open.filter(i => !i.assignees.length && (i.names.includes(UNTRIAGED) || (!i.names.length && !isCore(i.user.login)))),
    lapsed: lapsed.filter(i => !recent(i.since)).map(i => ({ ...i, note: `assigned ${day(i.since)}` })).sort(byDate),
    conflicts: open.map(i => ({ ...i, note: conflicts(i.names).join('; ') })).filter(i => i.note),
  };
}

const goldenFirst = (a, b) => Number(b.golden === 'identical') - Number(a.golden === 'identical') || a.number - b.number;

export function boardBody({ prs, lists, config, owner, repo, core }) {
  const url = (kind, q) => `https://github.com/${owner}/${repo}/${kind}?q=${encodeURIComponent(`${kind === 'pulls' ? 'is:pr' : 'is:issue'} is:open ${q}`)}`;
  const cap = config.sectionCap;
  const line = (e) => `- #${e.number} ${escapeText(e.title)}${e.login ? ` (${escapeText(e.login, 40)})` : ''}${e.note ? `: ${e.note}` : ''}`;
  const section = (title, list, more) => [
    `### ${title} (${list.length})`, '', ...(list.length ? list.slice(0, cap).map(line) : ['- none']),
    ...(list.length > cap ? [`- [+${list.length - cap} more](${more})`] : []), '',
  ];
  const numbers = (list) => (list.length ? `: ${list.slice(0, cap).map(e => `#${e.number}${e.pending.includes(REVIEW_AGAIN) ? ` (${REVIEW_AGAIN})` : ''}`).join(' ')}${list.length > cap ? ` +${list.length - cap} more` : ''}` : '');
  const outside = prs.filter(p => !p.core).sort((a, b) => a.number - b.number);
  const review = (p) => ({ ...p, note: [p.merge && '**ready to merge**', p.risk.length && p.golden && `golden ${p.golden}`, `+${p.additions} -${p.deletions}`, p.dependencies && 'changes dependencies', ...p.pending.filter(x => !(p.risk.length && x.startsWith('golden')))].filter(Boolean).join(', ') });
  const ready = outside.filter(p => p.state === 'ready').map(review);
  const low = ready.filter(p => !p.risk.length), high = ready.filter(p => p.risk.length);
  const isQuick = (p) => !p.pending.length && !p.dependencies && p.size <= config.quickLines;
  const waiting = outside.filter(p => p.state === 'author').map(p => ({ ...p, note: [p.author[0], ...p.maintainer].join('; ') }));
  const state = (s) => outside.filter(p => p.state === s);
  const others = waiting.filter(p => !p.risk.length), drafts = state('draft'), cores = prs.filter(p => p.core);
  const mine = `label:"${MAINTAINER}"`, theirs = `label:"${AUTHOR}"`;
  return [
    BOARD_MARK, 'Outside pull requests and issues that need a core maintainer, most useful first.', '',
    ...section('Quick merges', low.filter(isQuick).sort((a, b) => a.size - b.size || a.number - b.number), url('pulls', `${mine} -label:"${RISK}"`)),
    ...section('Other low-risk pull requests', low.filter(p => !isQuick(p)), url('pulls', `${mine} -label:"${RISK}"`)),
    ...section('High-risk pull requests ready for review', high.sort(goldenFirst), url('pulls', `${mine} label:"${RISK}"`)),
    ...section('Needs a maintainer action', state('maintainer').map(p => ({ ...p, note: [...p.maintainer, ...p.pending.filter(x => x === REVIEW_AGAIN)].join('; ') })), url('pulls', mine)),
    ...section('Assignment requests', lists.asks, url('issues', `label:"${REQUESTED}"`)),
    ...section('Untriaged issues', lists.untriaged, url('issues', `label:"${UNTRIAGED}"`)),
    ...section('Lapsed assignments', lists.lapsed, url('issues', 'assignee:*')),
    ...section('Label conflicts', lists.conflicts, url('issues', `label:"${RISK}","good first issue"`)),
    ...section('High-risk pull requests waiting on their author', waiting.filter(p => p.risk.length), url('pulls', `${theirs} label:"${RISK}"`)),
    '### Not waiting on a maintainer', '',
    `- [Other pull requests waiting on their author](${url('pulls', `${theirs} -label:"${RISK}"`)}): ${others.length}`,
    `- [Drafts](${url('pulls', `label:"${PROGRESS}"`)}): ${drafts.length}`,
    `- Blocked (${state('blocked').length})${numbers(state('blocked'))}`,
    `- Stale, no author activity for ${config.staleDays} days (${state('stale').length})${numbers(state('stale'))}`,
    `- [Core maintainers](${url('pulls', core.map(c => `author:${c}`).join(' '))}) and bots: ${cores.length}`, '',
    '<sub>Maintained by the PR triage workflow; edits are overwritten.</sub>',
  ].join('\n');
}

// Counts every HTTP request the client sends, pages included.
function countRequests(github) {
  const count = { rest: 0, graphql: 0 };
  github.hook?.before('request', (o) => { count[/\/graphql$/.test(o.url) ? 'graphql' : 'rest']++; });
  return count;
}

// Every write goes through `write`: always logged, sent only when live.
function recorder(github, { owner, repo }, live) {
  const out = { log: [], writes: 0 };
  out.write = async (what, fn) => {
    out.log.push(`${live ? 'did' : 'would'} ${what}`);
    out.writes++;
    if (live) return fn();
  };
  out.removeLabel = (n, name) => out.write(`remove ${name} from #${n}`, async () => {
    try {
      await github.rest.issues.removeLabel({ owner, repo, issue_number: n, name });
    } catch (e) {
      if (e.status !== 404) throw e; // already gone
    }
  });
  return out;
}

// A push by an outsider ends the approval of changed defaults, and so does a reopening by anyone: a
// push to a closed pull request sends no event. Only that event's own run knows, so kornia-slam
// calls this in a job of its own, which no queue drops and `minRemaining` does not stop; kornia-rs
// has no such label. If the job fails, run it again by hand. A reopening by the assignment gate
// starts no workflow and is not seen.
export async function revokeDefaults({ github, context, core, gateYaml, config, live }) {
  const { action, sender, pull_request: pr } = context.payload;
  const out = recorder(github, context.repo, live);
  const outside = !coreFromGate(gateYaml).some(c => same(c, sender.login));
  if (context.eventName === 'pull_request_target' && (action === 'reopened' || (action === 'synchronize' && outside))
      && pr.labels.some(l => l.name === config.defaultsLabel)) await out.removeLabel(pr.number, config.defaultsLabel);
  await core.summary.addRaw(`### Approval of changed defaults\n\n- ${out.log[0] || 'nothing to remove'}\n`).write();
  return { writes: out.writes, log: out.log };
}

export async function triage({ github: client, context, core, gateYaml, config, live, now = Date.now() }) {
  const { owner, repo } = context.repo;
  const CORE = coreFromGate(gateYaml);
  const isCore = (l) => CORE.some(c => same(c, l));
  // Free to read. Stopping here leaves the hourly budget to the workflows that gate pull requests.
  const { remaining } = (await client.request('GET /rate_limit')).data.resources.core;
  if (!(remaining >= config.minRemaining)) {
    await core.summary.addRaw(`### PR triage: skipped\n\n${remaining} REST requests left this hour, ${config.minRemaining} needed. Nothing was read or written.\n`).write();
    return { writes: 0, log: [], board: null, requests: { rest: 0, graphql: 0 } };
  }
  const requests = countRequests(client);
  const github = remembering(client);
  const recorded = recorder(github, context.repo, live);
  const { log, write, removeLabel } = recorded;
  const mainBranch = context.payload?.repository?.default_branch || 'main';
  const addLabel = (n, name) => write(`add ${name} to #${n}`, () => github.rest.issues.addLabels({ owner, repo, issue_number: n, labels: [name] }));
  const required = await requiredChecks(github, owner, repo, mainBranch);
  if (!config.risk?.high?.length) throw new Error('no risk globs in the triage config');
  // A failed assignment run throws too: without it a pull request the gate would close looks ready.
  const assignment = await assignmentProblems(github, context, gateYaml);
  const ctx = { config, required, isCore, merged: new Map(), runId: context.runId };
  const pulls = await github.paginate(github.rest.pulls.list, { owner, repo, state: 'open', per_page: 100 });
  const prs = [];
  for (const pr of pulls) {
    const n = pr.number, login = pr.user.login;
    const names = pr.labels.map(l => l.name);
    for (const l of names.filter(l => l.startsWith('triage:'))) await removeLabel(n, l); // the retired label set
    if (isCore(login) || pr.user.type === 'Bot') {
      prs.push({ number: n, core: true });
      continue;
    }
    const info = await gather(github, owner, repo, pr, ctx);
    const c = classify(info, { config, required, assignment: assignment.get(n), now, mainBranch });
    for (const l of names.filter(l => TURNS.includes(l) && l !== c.label)) await removeLabel(n, l);
    if (!names.includes(c.label)) await addLabel(n, c.label);
    if (c.riskFound && !names.includes(RISK)) await addLabel(n, RISK);
    if (!c.riskFound && names.includes(RISK) && info.riskByBot) await removeLabel(n, RISK);
    if (config.comment) {
      const body = commentBody(c, info.defaultsDroppedByBot);
      const mine = info.comments.find(x => x.user && x.user.login === BOT && (x.body || '').startsWith(MARK));
      if (!mine) await write(`comment on #${n}`, () => github.rest.issues.createComment({ owner, repo, issue_number: n, body }));
      else if (mine.body !== body) await write(`edit the comment on #${n}`, () => github.rest.issues.updateComment({ owner, repo, comment_id: mine.id, body }));
    }
    prs.push({ ...c, number: n, title: pr.title, login, additions: info.additions, deletions: info.deletions });
    const why = [...c.blocked, ...c.maintainer, ...c.author, ...c.pending].join('; ');
    log.push(`#${n} @${login}: ${c.state}, ${c.label}${why ? ` (${why})` : ''}${c.risk.length ? `; ${RISK}: ${c.risk.join(', ')}` : ''}`);
  }
  const items = await github.paginate(github.rest.issues.listForRepo, { owner, repo, state: 'open', per_page: 100 });
  const isBoard = (i) => i.user.login === BOT && (i.body || '').startsWith(BOARD_MARK);
  const issues = items.filter(i => !i.pull_request);
  const existing = issues.find(isBoard);
  const lists = await issueLists(github, { owner, repo, issues: issues.filter(i => !isBoard(i)), pulls, isCore, config, now });
  const board = boardBody({ prs, lists, config, owner, repo, core: CORE });
  if (!existing) {
    const made = await write('create the board issue', () => github.rest.issues.create({ owner, repo, title: BOARD_TITLE, body: board }));
    if (live && made) {
      try {
        await github.graphql('mutation($id:ID!){pinIssue(input:{issueId:$id}){issue{number}}}', { id: made.data.node_id });
      } catch (e) {
        core.info(`could not pin the board: ${e.message}`);
      }
    }
  } else if (existing.body !== board) {
    await write(`edit the board #${existing.number}`, () => github.rest.issues.update({ owner, repo, issue_number: existing.number, body: board }));
  }
  await core.summary.addRaw([
    `### PR triage: ${live ? 'live' : 'dry run'}`, '', `${pulls.length} open pull requests, ${recorded.writes} writes, ${requests.rest} REST and ${requests.graphql} GraphQL requests.`, '',
    ...log.map(l => `- ${l}`), '', '<details><summary>Board</summary>', '', board, '', '</details>', '',
  ].join('\n')).write();
  return { writes: recorded.writes, log, board, requests };
}
