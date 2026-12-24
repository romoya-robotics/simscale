# Code review

## Review the code

- Before inspecting the changes, read this guide from the rules commit that `docs/agents/workflow.md` specifies.
- Check the code against the applicable rules in `AGENTS.md` and `docs/agents/`.
- In your report, give the rules commit and the git blob id of this guide.
- For each finding, give the file, line, failure, and evidence.
- If you find nothing, say so.

## When you ask another agent to review code

- Compare the reviewer's rules with yours as `docs/agents/workflow.md` specifies.
- If the rules differ or you cannot verify them, start a new reviewer with your rules commit.
- In each brief, name the assigned rules commit and `docs/agents/review.md`.
- Tell the reviewer to read the full guide from that commit before inspecting the changes.
- Require the reviewer to follow the guide and report both ids.
- Tell the reviewer to stop the review and report any failure to read the guide.
- If a required reviewer lacks access, report the review as blocked. Never expand access or skip a required reviewer.

## Check each report

1. Check that the report names the assigned rules commit and the guide's blob id at that commit.
   Verify that the rules at that commit still match yours.
2. For each review, including repeats, verify that the reviewer received the full guide before inspecting the changes.
   - Use the tool output from that review as evidence. A blob id alone identifies only the version.
   - When sharing the guide is permitted, a brief containing its exact text before the changes also proves delivery.
   - Even with that brief, require the reviewer to read the guide from the rules commit.

If either check fails or lacks evidence, reject the report and explain why.
