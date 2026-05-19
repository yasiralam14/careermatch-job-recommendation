#!/usr/bin/env bash
set -euo pipefail

REPO_NAME="${1:-careermatch-job-recommendation}"
VISIBILITY="${2:-public}"
DESCRIPTION="CareerMatch: end-to-end ML lifecycle project for personalized job recommendation and ranking."

if [[ "${VISIBILITY}" != "public" && "${VISIBILITY}" != "private" ]]; then
  echo "Visibility must be either 'public' or 'private'." >&2
  exit 2
fi

if ! gh auth status -h github.com >/dev/null 2>&1; then
  echo "GitHub CLI is not authenticated. Run: gh auth login -h github.com" >&2
  exit 1
fi

if git remote get-url origin >/dev/null 2>&1; then
  echo "Remote 'origin' already exists:"
  git remote get-url origin
  echo "Pushing current branch to origin."
  git push -u origin main
  exit 0
fi

gh repo create "${REPO_NAME}" \
  "--${VISIBILITY}" \
  --source=. \
  --remote=origin \
  --description "${DESCRIPTION}" \
  --push

gh repo edit "${REPO_NAME}" \
  --add-topic machine-learning \
  --add-topic recommender-system \
  --add-topic ranking \
  --add-topic fastapi \
  --add-topic wandb

echo "Published ${REPO_NAME}."

