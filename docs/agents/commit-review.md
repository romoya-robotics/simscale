# Commit review

Before each commit, Claude Code and Codex each review the staged changes.

## When to review

- Before each commit, have Claude Code and Codex each review the staged changes.
- After you run the checks that `AGENTS.md` names for the commit, start the reviews.

## How to run the reviewers

- Start each reviewer as a new process of its tool. Give it no context from your session other than its brief.
- Run the two reviewers at the same time.
- While the reviewers run, do not change the staged changes.
- Run each reviewer with settings that do not let it change files.
- Write each brief as "Subagent briefs" in `docs/agents/workflow.md` says.
- Give both reviewers the same brief. Also put these parts in the brief:
  - the intent of the commit
  - an instruction to read the staged changes from git
  - `AGENTS.md` and `docs/agents/` as the rules to check
  - the goal to report each finding with its file and line, the failure, and the evidence
  - the check that shows when the goal is met. The report gives each finding in that form, or says that there are none.
- Put no finding or conclusion of your own in the brief.
- When a reviewer exits with an error, or its report fails the check of its brief, do not commit. Tell the human the command, its output, and each finding of the other reviewer. Run no reviewer again until the human asks for it.
- When a reviewer runs for more than 30 minutes, stop it. Treat it as a reviewer that exits with an error.

## Findings

- A finding of this review is not a mistake. This is an exception to "When you are wrong" in `AGENTS.md`.
- When a staged file is a rules file or a gate document, do not fix a finding on it now. Give it to the next panel review of that file.
- Have the panel verify it as one of its own findings.
- Handle each other finding as "Rounds" says.
- When you open a PR or push to it, post one PR comment for its new commits. For each commit, give its hash and each finding of each reviewer. Give your action for each finding. When a reviewer found nothing, say so.

## Rounds

In a round, both reviewers review the same staged changes, and both reports pass the check of their brief. A review has at most three rounds.

1. Accept each finding whose evidence proves that the staged changes break the commit's intent, a task criterion, or a rule. Accept no other finding.
2. After round 1 or 2, fix each accepted finding whose fix fits the PR's scope and size limit. After the last of these fixes, start the next round.
3. The review ends after round 3, or after a round that led to no fix.
4. When the review ends with each accepted finding fixed, commit exactly the staged changes that the last round reviewed.
5. When it ends with accepted findings that are not fixed, tell the human each one. Ask whether to commit the staged changes as they are or to fix them. Until the human answers, do not commit. When the human asks for a fix, make it. Then start a new review at round 1.
6. Until the human asks for it, fix no finding except as step 2 says. Until then, start no work item or chore for a finding. This is an exception to "Pull requests" in `docs/agents/workflow.md`.
