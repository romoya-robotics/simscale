# Code review

## Before each review

- Before inspecting changes or requesting a review, read this full guide from the rules commit that `docs/agents/workflow.md` specifies.
- Use a tool that records the read and its full output for verification. Repeat the read for each review.
- If you cannot provide that evidence, stop the review and report why.

## Review the code

- Check the code against the applicable rules in `AGENTS.md` and `docs/agents/`.
- In your report, give the rules commit and the git blob id of this guide.
- For each finding, give the file, line, failure, and evidence.
- If you find nothing, say so.

## When you ask another agent to review code

- Keep each request, your rules commit, and your recorded read together for handoff.
- Compare the reviewer's rules with yours as `docs/agents/workflow.md` specifies.
- If the rules differ or you cannot verify them, start a new reviewer with your rules commit.
- In each brief, name the assigned rules commit and `docs/agents/review.md`.
- Require a recorded read of the full guide from that commit before the reviewer inspects the changes.
- Require the reviewer to follow the guide and report both ids.
- Tell the reviewer to stop and report any failure to read the guide or show the recorded read.
- If a required reviewer lacks access or cannot show the read, report the review as blocked.
- Never expand access or skip a required reviewer.

## Check each report

1. Check that the report names the assigned rules commit and the guide's blob id at that commit.
2. Check the tool records for this review, including each repeat.
   - Identify the original requester. If an agent requested the review, verify its own fresh read before it sent this request.
   - Verify that the reviewer read the guide from the assigned commit after assignment and before inspecting the changes.
   - For each read, verify that the agent used its own rules commit and that those rules still match yours.
   - Verify that each read succeeded. Match its full output against the guide at that agent's commit.
   - Never substitute a brief, a blob id, an agent's statement, or a previous read for a required record.

If either check fails or lacks evidence, reject the report and explain why.
