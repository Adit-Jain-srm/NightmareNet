const WEEK = 7 * 24 * 60 * 60 * 1000;
const STALE = "stale";

// Re-read candidates just before acting. A past changes-requested review may
// have been dismissed or superseded, even if it is still in the review history.
const QUERY = `
  query Inactivity($id: ID!, $after: String) {
    node(id: $id) {
      __typename
      ... on Issue {
        assignees(first: 10) { nodes { login } }
        linkedPRs: closedByPullRequestsReferences(first: 100, after: $after, includeClosedPrs: false) {
          nodes { state }
          pageInfo { hasNextPage endCursor }
        }
        comments(last: 1) { nodes { ...Reminder } }
      }
      ... on PullRequest {
        author { login }
        reviewDecision
        headRefOid
        comments(last: 1) { nodes { ...Reminder } }
        reviews(last: 1) { nodes { submittedAt } }
      }
      ... on Closable { closed }
      ... on UniformResourceLocatable { url }
      ... on Labelable { labels(first: 100) { nodes { name } } }
      ... on Comment { updatedAt }
    }
  }
  fragment Reminder on IssueComment {
    author { __typename login }
    createdAt
    body
  }
`;

function isStale(labels) {
  return labels.some(label => label.name.toLowerCase() === STALE);
}

function hasOpenPR(issue) {
  // GitHub can return merged links even with includeClosedPrs disabled.
  return issue.linkedPRs.nodes.some(pr => pr.state === "OPEN");
}

async function readCandidate(github, id) {
  let after = null;
  while (true) {
    const { node } = await github.graphql(QUERY, { id, after });
    if (!node || node.closed || node.__typename !== "Issue") return node;
    // A negative result is conclusive only after the last page.
    if (hasOpenPR(node) || !node.linkedPRs.pageInfo.hasNextPage) return node;
    after = node.linkedPRs.pageInfo.endCursor;
  }
}

function reminder(item) {
  if (item.__typename === "Issue") {
    const logins = item.assignees.nodes.map(user => user.login).sort();
    if (!logins.length || hasOpenPR(item)) return null;
    const people = logins.map(login => `@${login}`).join(" ");
    return {
      marker: `<!-- nightmarenet-inactivity:issue:${logins.join(",")} -->`,
      message: `${people} This issue has had no activity for 7 days. Please share a progress update, link your PR, or let us know if you're blocked.`,
    };
  }
  if (item.reviewDecision !== "CHANGES_REQUESTED") return null;
  const author = item.author ? `@${item.author.login} ` : "";
  return {
    marker: `<!-- nightmarenet-inactivity:pr:${item.headRefOid} -->`,
    message: `${author}Changes were requested on this PR and there has been no activity for 7 days. Please push an update or reply to the review to let us know what you need.`,
  };
}

function plan(item, lastStaleEvent, now) {
  if (!item || item.closed) return null;
  const notice = reminder(item);
  const comment = item.comments.nodes[0];
  const updated = Math.max(
    Date.parse(item.updatedAt),
    Date.parse(item.reviews?.nodes[0]?.submittedAt ?? item.updatedAt),
    Date.parse(comment?.createdAt ?? item.updatedAt),
  );
  const warned = comment?.author?.__typename === "Bot"
    && comment.author.login === "github-actions"
    && notice && comment.body.trimEnd().endsWith(notice.marker);

  if (isStale(item.labels.nodes)) {
    // Retain manual labels. Adding our own label also updates the item.
    if (lastStaleEvent?.actor?.login !== "github-actions[bot]") return null;
    if (!warned || updated > Date.parse(lastStaleEvent.created_at)) {
      return { action: "remove" };
    }
    return null;
  }
  if (!notice || !Number.isFinite(updated) || now - updated < WEEK) return null;

  // A response, review, new commit or reassignment starts a fresh cycle.
  if (warned && updated === Date.parse(comment.createdAt)) {
    return { action: "label" };
  }
  return {
    action: "warn",
    body: [
      notice.message,
      "After another 7 days without activity, we'll add the \`stale\` label. The bot won't close this or remove anyone's assignment.",
      notice.marker,
    ].join("\n\n"),
  };
}

async function run(github, repo, apply = false, now = Date.now()) {
  const issues = github.rest.issues;
  // The issues endpoint includes PRs. Collect the pages before writing so
  // reminders cannot move items between pages during this run.
  const open = await github.paginate(issues.listForRepo, {
    ...repo, state: "open", sort: "created", direction: "asc", per_page: 100,
  });
  const counts = { warn: 0, label: 0, remove: 0 };
  for (const entry of open) {
    if (!isStale(entry.labels)) {
      if (!entry.pull_request && !entry.assignees.length) continue;
      if (now - Date.parse(entry.updated_at) < WEEK) continue;
    }

    const node = await readCandidate(github, entry.node_id);
    if (!node || node.closed) continue;
    const target = { ...repo, issue_number: entry.number };
    let lastStaleEvent;
    if (isStale(node.labels.nodes)) {
      const events = await github.paginate(issues.listEvents, { ...target, per_page: 100 });
      lastStaleEvent = events.findLast(event =>
        event.event === "labeled" && event.label?.name.toLowerCase() === STALE);
    }

    const change = plan(node, lastStaleEvent, now);
    if (!change) continue;
    counts[change.action]++;
    console.log(`${apply ? "" : "Preview: "}${change.action} ${node.url}`);
    if (!apply) continue;
    if (change.action === "warn") {
      await issues.createComment({ ...target, body: change.body });
    } else if (change.action === "label") {
      await issues.addLabels({ ...target, labels: [STALE] });
    } else {
      await issues.removeLabel({ ...target, name: STALE });
    }
  }
  console.log({ apply, scanned: open.length, ...counts });
  return counts;
}

module.exports = { plan, run, QUERY };
