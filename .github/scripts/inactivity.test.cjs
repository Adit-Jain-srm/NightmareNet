const assert = require("node:assert/strict");
const test = require("node:test");
const { plan, run } = require("./inactivity.cjs");

const day = n => Date.UTC(2026, 0, 1) + n * 86_400_000;
const date = n => new Date(day(n)).toISOString();
const issue = {
  __typename: "Issue",
  url: "https://example.org/issues/1",
  updatedAt: date(0),
  assignees: { nodes: [{ login: "ada" }, { login: "lin" }] },
  linkedPRs: { nodes: [], pageInfo: { hasNextPage: false } },
  comments: { nodes: [] },
  labels: { nodes: [] },
};
const pr = {
  __typename: "PullRequest",
  url: "https://example.org/pull/2",
  updatedAt: date(0),
  author: { login: "sam" },
  reviewDecision: "CHANGES_REQUESTED",
  headRefOid: "abc",
  comments: { nodes: [] },
  labels: { nodes: [] },
};
const bot = { __typename: "Bot", login: "github-actions" };
const stale = { nodes: [{ name: "stale" }] };
const labelEvent = {
  event: "labeled", actor: { login: "github-actions[bot]" }, label: { name: "stale" },
  created_at: date(14),
};

function warned(item, at = 7, author = bot) {
  const { body } = plan(item, null, day(at));
  const comment = { createdAt: date(at), author, body };
  return { ...item, updatedAt: date(at), comments: { nodes: [comment] } };
}

test("only assigned issues without open PRs and PRs awaiting changes are eligible", () => {
  assert.equal(plan({ ...issue, assignees: { nodes: [] } }, null, day(30)), null);
  for (const reviewDecision of [null, "APPROVED", "REVIEW_REQUIRED"]) {
    assert.equal(plan({ ...pr, reviewDecision }, null, day(30)), null);
  }
  assert.equal(plan({ ...pr, reviews: { nodes: [{ submittedAt: date(29) }] } }, null, day(30)), null);
  assert.match(plan(issue, null, day(7)).body, /@ada @lin/);
  assert.match(plan(pr, null, day(7)).body, /@sam/);
});

test("any open linked PR suppresses issue warnings and stale labels", () => {
  const linkedPRs = {
    nodes: [{ state: "MERGED" }, { state: "CLOSED" }, { state: "OPEN", isDraft: true }],
    pageInfo: { hasNextPage: false },
  };
  assert.equal(plan({ ...issue, linkedPRs }, null, day(7)), null);
  const linkedAfterWarning = { ...warned(issue), linkedPRs };
  assert.equal(plan(linkedAfterWarning, null, day(14)), null);
  const labeled = { ...linkedAfterWarning, labels: stale, updatedAt: date(14) };
  assert.equal(plan(labeled, labelEvent, day(15)).action, "remove");
  assert.equal(plan(labeled, { actor: { login: "maintainer" } }, day(15)), null);
});

test("closed and merged PRs alone do not exempt an issue", () => {
  const linkedPRs = {
    nodes: [{ state: "CLOSED" }, { state: "MERGED" }],
    pageInfo: { hasNextPage: false },
  };
  assert.equal(plan({ ...issue, linkedPRs }, null, day(7)).action, "warn");
});

test("the daily check finds an open PR on a later page before writing", async () => {
  const cursors = [];
  const github = {
    rest: { issues: { listForRepo: "list" } },
    paginate: async () => [
      { number: 1, node_id: "issue", labels: [], assignees: issue.assignees.nodes, updated_at: date(0) },
    ],
    graphql: async (_, { after }) => {
      cursors.push(after);
      const linkedPRs = after
        ? { nodes: [{ state: "OPEN" }], pageInfo: { hasNextPage: false } }
        : { nodes: [{ state: "MERGED" }], pageInfo: { hasNextPage: true, endCursor: "next" } };
      return { node: { ...issue, linkedPRs } };
    },
  };
  const counts = await run(github, {}, true, day(15));
  assert.deepEqual(cursors, [null, "next"]);
  assert.deepEqual(counts, { warn: 0, label: 0, remove: 0 });
});

for (const item of [issue, pr]) {
  test(`${item.__typename} gets one warning, then a full week to respond`, () => {
    assert.equal(plan({ ...item, closed: true }, null, day(30)), null);
    assert.equal(plan(item, null, day(7) - 1), null);
    assert.equal(plan(item, null, day(7)).action, "warn");
    assert.equal(plan(warned(item), null, day(14) - 1), null);
    assert.equal(plan(warned(item), null, day(14)).action, "label");
    assert.equal(plan(item, null, day(40)).action, "warn");
    assert.equal(plan(warned(item, 40), null, day(46)), null);
    assert.equal(plan(warned(item, 40), null, day(47)).action, "label");
  });

  test(`${item.__typename} activity resets the warning and removes only automatic labels`, () => {
    const active = { ...warned(item), updatedAt: date(10) };
    assert.equal(plan(active, null, day(14)), null);
    assert.equal(plan(active, null, day(17)).action, "warn");
    const labeled = { ...warned(item), labels: stale, updatedAt: date(14) };
    assert.equal(plan(labeled, labelEvent, day(35)), null);
    const resumed = { ...labeled, updatedAt: date(15) };
    assert.equal(plan(resumed, labelEvent, day(16)).action, "remove");
    assert.equal(plan(resumed, { actor: { login: "maintainer" } }, day(16)), null);
  });
}

test("a new assignee, new PR head or copied marker cannot inherit a warning", () => {
  const reassigned = { ...warned(issue), assignees: { nodes: [{ login: "pat" }] } };
  assert.equal(plan(reassigned, null, day(14)).action, "warn");
  assert.equal(plan({ ...warned(pr), headRefOid: "def" }, null, day(14)).action, "warn");
  const copied = warned(issue, 7, { __typename: "User", login: "ada" });
  assert.equal(plan(copied, null, day(14)).action, "warn");
});

test("unassignment and approval clear automated stale labels", () => {
  const unassigned = { ...warned(issue), labels: stale, assignees: { nodes: [] } };
  const approved = { ...warned(pr), labels: stale, reviewDecision: "APPROVED" };
  assert.equal(plan(unassigned, labelEvent, day(15)).action, "remove");
  assert.equal(plan(approved, labelEvent, day(15)).action, "remove");
});

test("a reply restarts the clock even before the item timestamp catches up", () => {
  const replied = warned(pr);
  replied.comments.nodes = [{
    author: { __typename: "User", login: "sam" },
    createdAt: date(12),
    body: "I pushed a revision and requested another review.",
  }];
  assert.equal(plan(replied, null, day(14)), null);
  assert.equal(plan(replied, null, day(19)).action, "warn");
});

test("preview writes nothing and live runs only comment or update the stale label", async () => {
  const writes = [];
  const nodes = [issue, warned(pr), { ...issue, labels: stale, assignees: { nodes: [] } }];
  const entries = nodes.map((node, index) => ({
    number: index + 1, node_id: index, updated_at: node.updatedAt,
    labels: node.labels.nodes, assignees: node.assignees?.nodes, pull_request: node === nodes[1],
  }));
  const issues = {
    listForRepo: "list", listEvents: "events",
    createComment: async args => writes.push(["comment", args.issue_number]),
    addLabels: async args => writes.push(["add", args.issue_number, args.labels]),
    removeLabel: async args => writes.push(["remove", args.issue_number, args.name]),
  };
  const github = {
    rest: { issues },
    paginate: async method => method === "list" ? entries : [labelEvent],
    graphql: async (_, { id }) => ({ node: nodes[id] }),
  };
  await run(github, {}, false, day(14));
  assert.deepEqual(writes, []);
  await run(github, {}, true, day(14));
  assert.deepEqual(writes, [["comment", 1], ["add", 2, ["stale"]], ["remove", 3, "stale"]]);
});
