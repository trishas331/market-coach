import subprocess
import sys
from pathlib import Path

SCANNER = Path(__file__).resolve().parent.parent / "scripts" / "scan_secrets.py"


def test_finds_key_removed_from_history(tmp_path):
    def run(*a):
        subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)
    run("git", "init", "-q"); run("git", "config", "user.email", "t@t"); run("git", "config", "user.name", "t")
    fake = "sk-" + "proj-" + "AbCdEfGhIjKlMnOpQrStUvWxYz" + "123456"   # built at runtime so this file holds no key
    (tmp_path / "cfg.py").write_text(f'API_KEY = "{fake}"\n')
    run("git", "add", "-A"); run("git", "commit", "-qm", "leak")
    (tmp_path / "cfg.py").write_text('import os\nAPI_KEY = os.environ["API_KEY"]\n')
    run("git", "add", "-A"); run("git", "commit", "-qm", "fix")
    out = subprocess.run([sys.executable, str(SCANNER), str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 1 and "OpenAI key: history" in out.stdout


def test_placeholders_are_not_flagged(tmp_path):
    (tmp_path / "a.py").write_text('SEC = "Your Name your_email@example.com"\npassword = "<your password>"\n')
    out = subprocess.run([sys.executable, str(SCANNER), str(tmp_path)], capture_output=True, text=True)
    assert out.returncode == 0


def test_ignored_virtualenvs_are_skipped(tmp_path):
    def run(*a):
        subprocess.run(a, cwd=tmp_path, check=True, capture_output=True)
    run("git", "init", "-q")
    (tmp_path / ".gitignore").write_text(".venv*/\n")
    lib = tmp_path / ".venv-1" / "lib"
    lib.mkdir(parents=True)
    (lib / "pkg.py").write_text('author = "someone' + '@' + 'realmail.com"\n')
    out = subprocess.run([sys.executable, str(SCANNER), str(tmp_path)], capture_output=True, text=True)
    assert "realmail" not in out.stdout
