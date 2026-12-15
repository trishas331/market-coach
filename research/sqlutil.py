"""Run the .sql files in research/sql with simple $parameter substitution."""

from string import Template

from . import config as C


def render(name, **params):
    text = (C.SQL_DIR / name).read_text()
    return Template(text).substitute(**params)


def run_file(con, name, **params):
    """Execute every statement in a SQL file, in order."""
    sql = render(name, **params)
    for stmt in _split(sql):
        con.execute(stmt)


def _split(sql):
    """Split on semicolons that end a statement (outside comments and strings)."""
    stmts, buf, in_str = [], [], False
    for line in sql.splitlines():
        stripped = line.strip()
        if not in_str and stripped.startswith("--"):
            continue
        for ch in line:
            if ch == "'":
                in_str = not in_str
            buf.append(ch)
            if ch == ";" and not in_str:
                stmt = "".join(buf).strip().rstrip(";").strip()
                if stmt:
                    stmts.append(stmt)
                buf = []
        buf.append("\n")
    tail = "".join(buf).strip()
    if tail:
        stmts.append(tail)
    return stmts
