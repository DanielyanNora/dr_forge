#!/usr/bin/env bash
# Block accidental secret commits (primarily Anthropic API keys).
#
# Usage:
#   scripts/check_secrets.sh           # scan STAGED changes (use as a pre-commit hook)
#   scripts/check_secrets.sh --all     # scan the whole working tree (tracked + untracked, minus .gitignore)
#
# Exit 0 = clean, 1 = a likely secret was found (commit should be aborted).
set -euo pipefail

# Patterns that should never be committed. Anthropic keys are the main risk for this project.
PATTERNS='sk-ant-api[0-9]{2}-|sk-ant-[A-Za-z0-9_-]{20,}|ANTHROPIC_API_KEY[[:space:]]*=[[:space:]]*sk-|AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----'

if [[ "${1:-}" == "--all" ]]; then
  files=$(git ls-files --cached --others --exclude-standard)
else
  files=$(git diff --cached --name-only --diff-filter=ACM)
fi

# Never scan the example file (it intentionally contains the literal var name) or this script.
status=0
for f in $files; do
  [[ -f "$f" ]] || continue
  case "$f" in
    .env.example|scripts/check_secrets.sh) continue ;;
  esac
  if grep -EnI "$PATTERNS" "$f" >/dev/null 2>&1; then
    echo "[check_secrets] POSSIBLE SECRET in $f:"
    grep -EnI "$PATTERNS" "$f" | sed 's/\(sk-ant-[A-Za-z0-9_-]\{8\}\).*/\1…(redacted)/' | head -5
    status=1
  fi
done

if [[ $status -ne 0 ]]; then
  echo ""
  echo "[check_secrets] Commit blocked. Remove the secret (keys belong in ~/.anthropic_key or an"
  echo "[check_secrets] untracked .env), then re-stage. To override in an emergency: git commit --no-verify"
fi
exit $status
