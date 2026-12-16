---
name: publish-project-to-github
description: 'Publish or upload a local project to GitHub. Use when creating a GitHub repository, connecting a local Git repository to GitHub, preparing commits, pushing changes, or troubleshooting a project publication.'
argument-hint: 'GitHub owner/repository and desired visibility, if known'
user-invocable: true
---

# Publish a Project to GitHub

Help the user publish the intended project safely and verify that the requested branch reached the correct GitHub repository. Never claim a push succeeded based only on a local commit.

## Procedure

1. **Establish the destination.** Inspect the current directory and Git state (`git status --short --branch`, `git remote -v`). Ask for the GitHub owner/repository and whether it must be public or private if not already clear. Do not create a public repository or change an existing remote without explicit confirmation. Treat remote URLs as potentially sensitive; do not repeat embedded credentials or tokens.

2. **Check repository history and configuration.** Determine whether this is already a Git repository, whether it has commits, and whether `origin` points to the intended destination. Preserve existing commits and user changes. Do not reset history, force-push, or overwrite a remote branch. If the destination already contains work, fetch and inspect its relationship before proposing integration.

3. **Audit what could be published before staging.** Review `.gitignore`, tracked files, untracked files, and staged changes. Look for credentials, private configuration, tokens, private keys, personal information, biometric samples or templates, local databases, logs, caches, virtual environments, backups, and large generated/model files. Do not print secret values. Use an available secret scanner when practical; otherwise inspect names and relevant configuration safely. Ask before including ambiguous datasets, model artifacts, or other potentially sensitive material. Add or adjust ignore rules where appropriate, without removing files or changing user data.

   For this workspace, keep `firebase_config.json` and local account data out of Git; use `firebase_config.example.json` for a sanitized template. The existing ignore rules cover `database/`, backups, and `venv/`, but review model files, evaluation outputs, and any biometric data individually before publication.

4. **Prepare a reviewable commit.** Stage only intended files, preferably by explicit paths rather than `git add .`. Inspect `git diff --cached --stat` and `git diff --cached` before committing, taking care not to expose secret contents in chat. Confirm no secrets or unapproved private data are staged. Summarize the files and destination, then obtain confirmation before a commit or push if the user has not already clearly authorized those actions.

5. **Create or connect the GitHub repository.** Check GitHub CLI availability and authentication with `gh auth status` without displaying credentials. If the repository does not exist, create it with the confirmed owner/name and visibility; otherwise connect the local repository to the confirmed remote. If CLI authentication or permissions are unavailable, explain the blocker and give the user the minimum GitHub UI steps needed. Never ask the user to paste a token into chat.

6. **Push and verify.** Push the intended branch to the confirmed remote without force. Verify the remote URL and branch tracking state (`git remote -v`, `git status -sb`, and, when available, `gh repo view`). Report the repository, visibility if known, branch, and whether verification succeeded. If any command fails, report the exact non-sensitive error and stop before trying destructive workarounds.

## Completion Checks

- The destination owner/repository and visibility were confirmed.
- No secrets, biometric data, or other unapproved sensitive files were staged or pushed.
- The staged change was reviewed before commit.
- The push target and branch were verified after pushing.