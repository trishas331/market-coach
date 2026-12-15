"""Scan the working tree AND every commit in git history for secrets.

    python scripts/scan_secrets.py            # run from the repo root

It reports:
Only files that git would publish are scanned (git-ignored files such as
virtual environments and data/ are skipped), plus every commit in history.

  HIGH   - things that look like real credentials (API keys, tokens, private keys,
           hard-coded passwords) and sensitive files that were ever committed
  MEDIUM - email addresses (personal info, not a secret, but public once pushed)

Exit code 1 if any HIGH finding exists. For a second opinion, also run
`gitleaks detect` (brew install gitleaks) if you have it.
"""

import re
import subprocess
import sys
from pathlib import Path

HIGH = [
    ("AWS access key", r"\b(AKIA|ASIA)[0-9A-Z]{16}\b"),
    ("GitHub token", r"\b(gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b"),
    ("OpenAI key", r"\bsk-(proj-)?[A-Za-z0-9_\-]{20,}\b"),
    ("Anthropic key", r"\bsk-ant-[A-Za-z0-9_\-]{20,}\b"),
    ("Google API key", r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    ("Slack token", r"\bxox[abprs]-[A-Za-z0-9\-]{10,}\b"),
    ("Stripe live key", r"\b(sk|rk)_live_[A-Za-z0-9]{20,}\b"),
    ("Private key block", r"-----BEGIN ([A-Z ]+ )?PRIVATE KEY-----"),
    ("JSON Web Token", r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
    ("Hard-coded secret", r"(?i)\b(api[_-]?key|secret|token|passwd|password|access[_-]?key)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"),
]
MEDIUM = [("Email address", r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")]
SAFE_EMAILS = re.compile(r"@(example\.(com|org)|users\.noreply\.github\.com|anthropic\.com)$|^(a@b|you@example)", re.I)
SENSITIVE_FILES = re.compile(r"(^|/)(\.env(?!\.example$)(\..*)?|secrets\.toml|.*\.pem|id_rsa.*|credentials\.json|.*\.p12|.*\.key)$")
SKIP_DIRS = {".git", ".venv", "venv", "node_modules", "data", "cache", "__pycache__"}
PLACEHOLDER = re.compile(r"(?i)(your[_ ]|example|placeholder|changeme|xxxx|<.*>|\.\.\.)")


def mask(s):
    s = s.strip()
    return s if len(s) <= 12 else s[:6] + "…" + s[-4:]


def scan_text(text, where, findings):
    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in HIGH:
            for m in re.finditer(pat, line):
                if label == "Hard-coded secret" and PLACEHOLDER.search(m.group(0)):
                    continue
                findings.append(("HIGH", label, where(lineno), mask(m.group(0))))
        for label, pat in MEDIUM:
            for m in re.finditer(pat, line):
                if not SAFE_EMAILS.search(m.group(0)):
                    findings.append(("MEDIUM", label, where(lineno), m.group(0)))


def _tracked_or_publishable(root):
    """Files git would publish: tracked + untracked-but-not-ignored. None if not a git repo."""
    if not (root / ".git").exists():
        return None
    out = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=root,
                         capture_output=True, text=True, errors="ignore").stdout
    return [root / line for line in out.splitlines() if line.strip()]


def _skip(rel_parts):
    return any(part in SKIP_DIRS or part.startswith((".venv", "venv")) or part == "site-packages"
               for part in rel_parts)


def scan_tree(root, findings):
    files = _tracked_or_publishable(root)
    if files is None:
        files = [p for p in root.rglob("*") if p.is_file()]
    for p in files:
        if not p.is_file() or _skip(p.relative_to(root).parts):
            continue
        rel = str(p.relative_to(root))
        if p.stat().st_size > 2_000_000:
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:
            continue
        scan_text(text, lambda n, rel=rel: f"working tree: {rel}:{n}", findings)


def git(*args, root):
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, errors="ignore").stdout


def scan_history(root, findings):
    if not (root / ".git").exists():
        print("Not a git repo, so history was not scanned.")
        return 0
    commits = git("rev-list", "--all", root=root).split()
    # Every file ever added, including ones later deleted.
    for line in git("log", "--all", "--pretty=format:%h", "--name-only", "--diff-filter=A", root=root).splitlines():
        if SENSITIVE_FILES.search(line.strip()):
            findings.append(("HIGH", "Sensitive file committed", f"history: {line.strip()}", ""))
    # Every added line in every commit.
    log = git("log", "--all", "-p", "--no-color", "--pretty=format:@@COMMIT %h %ad", "--date=short", root=root)
    commit, path = "?", "?"
    for raw in log.splitlines():
        if raw.startswith("@@COMMIT "):
            commit = raw.split(" ", 1)[1]
        elif raw.startswith("+++ b/"):
            path = raw[6:]
        elif raw.startswith("+") and not raw.startswith("+++"):
            scan_text(raw[1:], lambda n, c=commit, p=path: f"history: commit {c} in {p}", findings)
    return len(commits)


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
    findings = []
    scan_tree(root, findings)
    n = scan_history(root, findings)
    findings = sorted(set(findings))
    print(f"Scanned {root} (working tree + {n} commits)\n")
    if not findings:
        print("No secrets or email addresses found.")
        return 0
    for sev, label, where, snippet in findings:
        print(f"[{sev}] {label}: {where}  {snippet}")
    high = [f for f in findings if f[0] == "HIGH"]
    print(f"\n{len(high)} HIGH, {len(findings) - len(high)} MEDIUM.")
    if any(f[2].startswith("history") for f in high):
        print("A credential appears in git history. Deleting it now does NOT remove it from history:\n"
              "rotate (revoke and replace) that key with the provider BEFORE making the repo public.")
    return 1 if high else 0


if __name__ == "__main__":
    sys.exit(main())
