# Commit review

Before each commit, Claude Code and Codex each review the staged changes.

## When to review

- Before each commit, have Claude Code and Codex each review the staged changes.
- After you run the checks that `AGENTS.md` names for the commit, start the reviews.

## How to run the reviewers

- Start each reviewer as a new process of its tool. Give it no context from your session other than its brief.
- Run the two reviewers at the same time.
- If either review must repeat, restart both together. Give both reviewers the same updated brief under the current rules.
- While the reviewers run, do not change the staged changes.
- Run each reviewer with settings that do not let it change files.
- Write each brief as "Subagent briefs" in `docs/agents/workflow.md` says.
- Give both reviewers the same brief. Also put these parts in the brief:
  - the intent of the commit
  - an instruction to read the staged changes from git
  - for a code review, the brief requirements in `docs/agents/review.md`
  - `AGENTS.md` and `docs/agents/` as the rules to check
  - the goal to report each finding with its file and line, the failure, and the evidence
  - the check that shows when the goal is met. The report gives each finding in that form, or says that there are none.
  - for a code review, all checks in "Check each report" in `docs/agents/review.md`
- Put no finding or conclusion of your own in the brief.
- When a reviewer exits with an error or its report fails any check in its brief, do not commit. Tell the human the command and its output.

## Findings

- A finding of this review is not a mistake. This is an exception to "When you are wrong" in `AGENTS.md`.
- When a finding is on a rules file or a gate document, do not fix it now. Give it to the next panel review of that file.
- Have the panel verify it as one of its own findings.
- Fix each other finding that its evidence proves.
- When the fix is outside the scope of the change, put it into a new work item or a chore.
- When a fix changes the staged changes, have both reviewers review them again.
- When you open a PR or push to it, post one PR comment for its new commits. For each commit, give its hash and each finding of each reviewer. Give your action for each finding. When a reviewer found nothing, say so.
