# Code review

## Review the code

- Use the version of this file that `docs/agents/workflow.md` specifies.
- Check the code against the applicable rules in `AGENTS.md` and `docs/agents/`.
- In your report, give the git blob id of `docs/agents/review.md` that you read.
- For each finding, give the file, line, failure, and evidence.
- If you find nothing, say so.

## When you ask another agent to review code

- In each brief, name the rules commit and `docs/agents/review.md`.
- Tell the reviewer to read and follow that version in full before inspecting code.
- Tell the reviewer to stop the review and report any failure to read it.
- Require the reviewer to include the file's git blob id in the report.
- Accept a report only if its blob id matches this file at that commit.
- If the report lacks the correct id, reject it and report the problem.
