# Task workflow

## Which version of the rules you follow

The rules are `AGENTS.md` and `docs/agents/`. Their text can differ between `origin/main`, a branch, a checkout, and your context. Follow one version:

- In the main session, when `origin/main` has the rules, follow the version there. After each fetch that moves `origin/main`, read it again.
  - At session start and after each such fetch, check the rules of each active subagent except scenario runs.
  - Before expanding an assignment, repeat this check for the new scope.
  - Compare `AGENTS.md` and `docs/agents/` at both commits. If both match, keep the assignment and its original rules commit.
  - If the rules differ, keep the assignment and its original rules commit only when you verify both conditions:
    - The changes do not affect the assigned work.
    - The assignment excludes performing or requesting code reviews, even through other agents.
  - In all other cases, including when you cannot verify the rules, end the old assignment. Tell the subagent to stop.
    - Even if you cannot reach it, reject further results from that assignment.
    - Preserve its edits. Resume unfinished work under your rules without sharing writable files with the old subagent.
  - At session start, after each such fetch, and at each handoff, recheck code reviews for unfinished work.
    - Exclude pre-commit reviews for commits already made. Do not reopen those commits.
    - Apply "Check each report" in `docs/agents/review.md` under your current rules, even for reports already accepted.
    - Check optional reports too. Discard rejected or unverifiable optional reports. They need no replacement.
    - If a required review was interrupted or its report is rejected or unverifiable, repeat it under your current rules.
- In the main session, while `origin/main` has no rules, follow the version in your checkout. Before you start a subagent, commit that version and push its branch. Start no task until the rules and `docs/tasks/_template/` are on `origin/main`.
- When `origin` has no `main` branch, ask the human to create it.
- In a subagent other than a scenario run, follow the version at the commit that your brief names. Read it from that commit, not from your files or your context. Do not switch to a newer version when `origin/main` moves.
  - When your brief names no commit, or a fetch cannot get that commit, stop. Report to the agent that started you.

## Changing the rules

- Change the rules only in a PR against `main`.
- In that PR, have the panel review the rules at the head commit. When the rules change after that review, have the panel review them again. Accept findings as step 2 of "Steps for each gate document" says. In each rules PR, fix findings on your own in at most one round. After that round, list each accepted finding that you did not fix in a PR comment. The human decides which ones to fix.
- Before you commit a rule change, compare each instruction before and after the change. Find each rule that it drops or weakens. Examples of a weaker rule are an instruction that becomes an exception, and one that covers fewer cases.
- When the PR drops or weakens a rule, say why in its body.
- Write no command lines, code, or scripts in the rules.
- In a rule that makes the agent wait, name the work that waits. An example is "Start no task until the rules and `docs/tasks/_template/` are on `origin/main`." The agent continues all other work.

## Words

### People and agents

- The panel is the review panel that `docs/agents/pstack.md` names.
- A scenario run is a subagent that runs one scenario of a skill, as `docs/agents/skills.md` says.

### Work and gates

- In this file, a document is a Markdown file that is not part of a skill.
- A task is one unit of product scope. Its folder is `docs/tasks/<NNN>-<slug>/`, where `<NNN>` is its number. The `_template` folder is not a task.
  - When a parent `design.md` lists the task, use the number that it gives.
  - Otherwise, use the number one above the highest number in use, or `001` when none is in use.
  - A number is in use when a task folder or a "Child tasks" list holds it, on `origin/main` or in an open gate PR.
- A task criterion is a row of the acceptance criteria table in `prd.md`.
- A work item is one change inside a task. Each work item is one branch and one PR.
- A gate document is a document that the human approves before you write code or tests for a task. Each task has two gate documents.
  - `prd.md` says what the task must do and why.
  - `design.md` says how to build the task. It splits the task into work items.
- A gate PR is a PR that holds a gate document.
- A child task is a task that the `design.md` of another task splits out. That other task is its parent task. A task is a child task only while that `design.md` is on `origin/main` or in an open gate PR. Split out a child task when a part needs its own `prd.md` and `design.md`. Otherwise, make the part a work item.
- A chore is a change of at most 100 lines that does not change the text or the scenarios of a skill. Count its lines as the "Pull requests" section of this file says, except that the lines of documents count too. It is one of these kinds:
  - a fix for a bug in merged work
  - a dependency update
  - a change to lint or CI configuration
  - a change to a document that is not a gate document
- Each change that is not a chore belongs to a task. A PR that was opened before a rule merged need not follow that rule. A later PR fixes each break of it. This is an exception to each rule of `AGENTS.md` and `docs/agents/`. The exception does not cover `docs/agents/review.md` or any rule that requires its use or verification. Assignment checks, handoffs, and the rule to repeat both commit reviews also apply to older PRs. When the human calls a change a task, it is a task, even when it fits the chore definition.

## Task lifecycle

A task moves through these states in this order.

| State | You produce | The state ends when |
| --- | --- | --- |
| 1. PRD | `prd.md` | `prd.md` is approved |
| 2. Design | `design.md`, with the plan in its "Work items" section | `design.md` is approved |
| 3. Work items | one PR for each work item | each work item passes its criteria and is merged into `main` |
| 4. Done | a comment with the task results | each task criterion passes on `origin/main` |

When `design.md` is approved and all its work items are merged, start the Done state without waiting for a request.

1. Run each task criterion command on `origin/main`.
2. Post all results and the commit hash in one comment, with `Task results: <NNN>` as its second line. Post it on the PR of the work item that merged last. When the task has no work items, post it on the gate PR of its `design.md`.
3. Ask the human to judge each `human` row. Post each verdict as a comment on that PR, with a quote of the human's words.
4. When a criterion fails, treat the failure as a mistake, as `AGENTS.md` says.

### Approval

The human approves a gate document by merging its PR into `main`. Check approval only from `origin/main` and the PR comments. A gate document is approved only when all three conditions below are true. Nothing else is approval, not even a "yes" in chat.

1. Its blob id on `origin/main` equals its reviewed blob.
2. Its `Reviewed against` line names exactly the documents that the rules below list. On `origin/main`, each one has the blob id that the line gives.
3. Each of those documents is approved.

These rules define the reviewed blob and the `Reviewed against` line:

- The reviewed blob is the git blob id of the document text that the panel last reviewed. Its reviewed-blob record is a PR comment with exactly two lines: `Agent comment`, then `Reviewed blob: <path> <blob id>`.
- When a path has more than one reviewed-blob record, find the last PR that merged a change to that path. Use the newest record on that PR.
- The `Reviewed against` line of a gate document names exactly these documents, each by path and blob id:
  - In `design.md`: the `prd.md` of its task.
  - In the `prd.md` of a child task: the `prd.md` and the `design.md` of its parent task.
  - In any other `prd.md`: none.

### Steps for each gate document

Do these steps for a task, not for a work item. Do them for `prd.md` in state 1 and for `design.md` in state 2.

1. Copy its template from `docs/tasks/_template/` on `origin/main` into the task folder. Fill in each section.
2. Review the document with the panel. Accept a finding that the output of a command proves. Also accept these findings, which quoted lines of the documents prove:
   - two quoted lines that conflict
   - a requirement that no line meets
   - a case where obeying every line gives a result that another quoted line or `prd.md` forbids
3. Change the document to fix each accepted finding. Do this step at most once for each document in each gate PR, counting the PR that the change will go in.
   - When this step already ran for that PR, do not change the document. List each accepted finding in the PR comment of step 5.
   - The human then asks for the changes that they want, as step 6 says.
4. When the document changed after the last panel review, have the panel review it again. Review the commit that goes in the PR. When you accept a new finding, go back to step 3.
5. Open one PR against `main` that holds only that gate document. When that PR is already open, push to it. Otherwise, base its branch on `origin/main`. Post the findings and your action for each one as a PR comment. Then post each reviewed-blob record in its own comment.
6. Tell the human that the PR waits for their review and merge. Until the document is approved, start no later state of the task and nothing that needs the document. When the PR closes without a merge, or its base changes from `main`, ask the human what to do. When the human asks for a change, make it and go back to step 4.
7. When the human merges the PR, fetch `origin` and check whether the document is approved. When it is, continue the task at its first unfinished state. Otherwise, do the first of these that applies:
   - When the `Reviewed against` line names the wrong documents, fix it and go back to step 2.
   - When a document that its `Reviewed against` line names is not approved, stop the steps for this document. When that document is approved, do step 7 again.
   - When that line gives a blob id that differs from `origin/main`, update the line and go back to step 2.
   - Otherwise, have the panel review the document on `origin/main`. When you accept no finding, post the reviewed-blob record on the last PR that merged a change to it. Then do step 7 again. Otherwise, go back to step 3.

When you expect a task to need one work item, you can write `design.md` before `prd.md` is approved. Put both documents in one PR, and post a reviewed-blob record for each. Before each panel review, set the `Reviewed against` line of `design.md` to the blob id of `prd.md` in that commit. This is the one exception to the state order and to step 5.

### Rules in every state

- To settle a design question, you can build a prototype before `design.md` is approved. Keep the prototype outside the repo.
- To change an approved gate document, edit it. Then do steps 2 to 7 of "Steps for each gate document".
- When a fetch shows that an approved gate document is no longer approved, stop all work that needs it. Then do step 7 of "Steps for each gate document" for it.

## Acceptance criteria

Write the acceptance criteria as a table with these columns:

| Column | Content |
| --- | --- |
| ID | A stable id, such as `T3` in `prd.md` or `012.2.1` in `design.md`. |
| Criterion | One behavior that a user of the result can see. |
| Check | How to check the criterion, as the first three rules below say. |

- Unless the row is `human`, write one command in the Check cell of `design.md`. The command exits 0 only on a pass. Label a command that does not exist yet `proposed`.
- Unless the row is `human`, write the word `command` in the Check cell of `prd.md`. `design.md` names the command.
- When no command can measure the criterion, write `human` and the reason in the Check cell. Only the human judges a `human` row.
- Add no criterion that is allowed to fail.
- Give each measured quantity its threshold and its unit. Put them in the command, in the criterion, or in a section of the same document that the criterion names.
- When the gate documents of a task state a threshold twice or more, make each statement pass the same values. For example, "below 5 cm" and "below 0.05 m" agree. "Below 0.01 m/s" and "at most 0.01 m/s" do not, because only the second passes 0.01 m/s.
- When a requirement in `prd.md` limits run time or compute cost, add a task criterion that checks that limit.
- Make each command run a test or a script in the repo.

## Pull requests

- Until each command of a work item passes, do not open its PR. In its body, list the ID and the result of each criterion. For a `human` row, write `human`. The human judges that row before the merge. Put the full output of each command in a PR comment. In that output, replace each path that is true only on one machine with a placeholder, such as `<repo>`.
- A chore needs no gate documents. Start the body of a chore PR with the word `Chore` and the kind of chore. When a command can prove the change, give it with its output. Otherwise, quote the lines that prove it. All other rules apply to a chore.
- Name the branch of a work item `task/<NNN>.<m>-<slug>`. Start its PR body with the work item id.
- Name the branch of a chore `chore/<slug>`.
- Name the branch of a gate PR `task/<NNN>-<slug>-gate-<n>`, where `<n>` is the next unused number for the task.
- Never rename the head branch of an open PR. GitHub treats the rename as a deletion of the branch, and it closes the PR.
- In a work item, add, change, or delete only the files that `design.md` lists for that work item. The one exception is to remove code that the work item makes unused. A chore PR changes only what its title names. Put other work that you find into a new work item or a chore.
- Documents, lock files, and binary files count as zero toward the 300-line limit of `AGENTS.md`.
- A data file that the PR copies unchanged from another source also counts as zero. Name its source in the PR body.
- Count the lines of a PR right after a fetch. Count from the merge base of its branch and its base branch on `origin`. Count each added line and each deleted line, with git rename detection on. Count a renamed file by its changed lines only. The total that GitHub shows includes documents, so it is not the count.
- When a change cannot fit in 300 lines, stop before you open the PR. Tell the human the count and the reason. Open the PR only after the human confirms, and quote the confirmation in the PR body.
- Plan each work item at 250 lines of code or fewer, because estimates are often too low. When a work item cannot be split into parts of 250 lines or fewer, explain it in `design.md`. Give its estimate and the reason.
- In the estimate of a work item, count the lines of its tests as lines of code.
- For each work item that adds or changes code, list each test file in its files. When it needs no new test, state why.
- After a work item is merged into `main`, run each command of the work item again on `origin/main`. Treat a failure as a mistake.

## Recording a mistake

Do these steps for step 6 of "When you are wrong" in `AGENTS.md`, in the same session.

1. When the fix needs a task, open the gate PR for the `prd.md` of that task in this session.
   - In `prd.md`, add a criterion that names the rule. The criterion passes with the fix and fails when the mistake returns. When that criterion has a command, build its check in the first work item.
   - When the rules and the templates are not yet on `origin/main`, put off that gate PR until they merge.
2. Put the rule change in a PR. In its body, state the mistake and its root cause in two sentences or fewer.
   - While `origin/main` has no rules, use the open PR that adds the rules.
   - Otherwise, when the change is a chore, open a chore PR in this session.
   - Otherwise, make the change a task, as step 1 says.
3. Save the rule and each fix that step 1 put off in one `feedback` memory file for that mistake. Only this step decides when to delete a memory file. Delete that file and its pointer when both of these are true:
   - The rules on `origin/main` hold its full rule and scope.
   - Each gate PR that step 1 put off is open or merged.

## Sessions and subagents

- Run each git and GitHub command from the root of the checkout that holds your change.
- In a fork, the GitHub CLI can target the parent repo. Run each GitHub CLI command against the repo of `origin`.
- When the GitHub CLI default repo is not the repo of `origin`, set it to that repo.
- Only the main session opens a gate PR, checks approval, or does the Done state.

### Session start

At the start of each main session, do steps 1 and 2 before any other work. Do steps 3 to 7 before you start a task, a work item, or a chore.

1. Fetch `origin`. Read the version of the rules that "Which version of the rules you follow" names.
2. Read each `feedback` memory file that `MEMORY.md` points to. When the rules and templates are on `origin/main`, open each gate PR that those files put off. Skip one that is already open or merged.
3. Check each gate document on `origin/main` for approval. For each one that is not approved, do step 7 of "Steps for each gate document".
4. Find each gate PR that closed without a merge and has no newer PR for its document. When no PR comment holds the human's answer, ask the human what to do. Post the answer as a PR comment.
5. Find each task whose `design.md` is approved and whose work items are all merged into `main`.
   - When it has no results comment, do the Done state.
   - When its newest results or a later verdict fail and `origin/main` has moved past the tested commit, do it again.
   - When a `human` row has no posted verdict, ask the human again.
6. Find each open PR that an agent opened to change the rules. When its branch does not hold `origin/main`, merge `origin/main` into it. Resolve the conflicts. When the merge changes a rules file on the branch, have the panel review the rules again. Then push the branch. Do not merge `origin/main` into any other branch at session start.
7. Delete each memory file that step 3 of "Recording a mistake" says to delete, with its pointer.

### Subagent briefs

- In each subagent brief except that of a scenario run, name the pushed commit of the rules that you follow. Also give the text of each `feedback` memory file.
- In the brief for a work item, also name the work item and the path of `design.md`. Give the subagent the goal to pass each command of that work item.
