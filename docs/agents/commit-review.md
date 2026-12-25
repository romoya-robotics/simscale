# Commit review

## When to review

- Before each commit, have Claude Code and Codex each review the staged changes.
- After you run the checks that `AGENTS.md` names for the commit, start the reviews.

## How to run the reviewers

- Start each reviewer as a new process of its tool. Give it no context from your session other than its brief.
- Run the two reviewers at the same time.
- When repeating either review, restart both together with the same updated brief under the current rules.
- Apply the retry and round rules below even at handoff.
- While the reviewers run, do not change the staged changes.
- Run each reviewer with settings that do not let it change files.
- Write each brief as "Subagent briefs" in `docs/agents/workflow.md` says.
- Give both reviewers the same brief. Also put these parts in the brief:
  - the intent of the commit
  - an instruction to read the staged changes from git
  - for a code review, the brief requirements in `docs/agents/review.md`
  - `AGENTS.md` and `docs/agents/` as the rules to check
  - for a work item, an instruction to check the applicable criteria in `prd.md` and `design.md`, except `human` rows
  - the goal to report each finding with its file and line, the failure, and the evidence
  - the check that shows when the goal is met. The report gives each finding in that form, or says that there are none.
    - For a code review, include all checks from "Check each report" in `docs/agents/review.md` in this check.
- Put no finding or conclusion of your own in the brief.
- When a reviewer runs for more than 30 minutes, stop it. Treat it as a reviewer that exits with an error.
- If either reviewer exits with an error or its report fails the brief's check, do not commit. Tell the human the command, its output, and each finding of the other reviewer. Until the human requests a retry, run neither reviewer again. On a retry, run both reviewers again in the same round.

## Findings

- A finding of this review is not a mistake. This is an exception to "When you are wrong" in `AGENTS.md`.
- When a staged file is a rules file or a gate document, do not fix a finding on it now. Give it to the next panel review of that file.
- Have the panel verify it as one of its own findings.
- Tell the human about each proved bug that the staged changes neither cause nor worsen.
- Handle each finding that does not go to the panel as "Rounds" says.
- When you open a PR or push to it, post one PR comment for its new commits. For each commit, give its hash and each finding of each reviewer. Give your action for each finding. When a reviewer found nothing, say so.

## Rounds

A review has at most three rounds. Use one version of the staged changes for both reviewers and all attempts in a round.

For each fix, stage only the changes needed to resolve the finding. Before you mark the finding fixed or start another round, check that the staged changes resolve it.

A round ends only when both reviewers exit successfully and both reports pass the brief's check in the same attempt. At the end of each round, follow these steps.

1. Include findings from failed attempts in this round. Accept each finding that proves staged changes violate commit intent, a task criterion, a work item criterion, or a rule. For a `human` row, require the human's verdict as proof. Accept no other finding.
2. An accepted finding stays open until you fix it or the human chooses to leave it unfixed. While the finding and its evidence remain unchanged, honor that choice across reviews of this commit.
3. If a rules PR has used its one automatic fix round, go to step 4. After round 1 or 2, fix each open finding whose fix fits the PR's scope and size limit. In a rules PR, these fixes use the one round allowed by "Changing the rules" in `docs/agents/workflow.md`. If you made fixes, start the next round after the last fix. Otherwise, go to step 4.
4. After round 3 or a round with no fixes, end the review. If findings remain open, tell the human about each one. Identify any fixes outside the PR's scope or size limit. Ask which to fix in this commit and which to leave unfixed. Until the human decides each open finding, do not commit or make further fixes.
5. Make any remaining fixes the human requested for this commit. Recheck each accepted finding against the staged changes. If it remains unresolved and no decision to leave it unfixed applies under step 2, reopen it. If the staged changes differ from those in the last round, start a new review at round 1. If they match but findings remain open, return to step 4. If they match and no findings remain open, commit exactly the staged changes from the last round.

Except in step 3, fix only findings the human asks you to fix. Without a request for a work item or chore for a specific finding, start neither for that finding. This is an exception to "Pull requests" in `docs/agents/workflow.md`.
