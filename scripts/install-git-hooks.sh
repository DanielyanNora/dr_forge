#!/usr/bin/env bash
# Install dr_forge's git pre-commit hook (secret scan). Run once after cloning:
#   bash scripts/install-git-hooks.sh
set -euo pipefail
repo_root="$(git rev-parse --show-toplevel)"
hook="$repo_root/.git/hooks/pre-commit"
cat > "$hook" <<'EOF'
#!/usr/bin/env bash
exec "$(git rev-parse --show-toplevel)/scripts/check_secrets.sh"
EOF
chmod +x "$hook"
echo "Installed pre-commit secret scan -> $hook"
