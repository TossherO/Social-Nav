"""Small immutable records and tabular exports. Never load executable state."""
import csv
import hashlib
import json
import os
from pathlib import Path
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return Path(path).read_text(encoding='utf8')


def load(path):
    return json.loads(read(path), parse_constant=bad_number)


def bad_number(value):
    raise ValueError(f'非有限数值 {value}')


def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(',', ':'))


def digest(obj):
    return hashlib.sha256(compact(obj).encode()).hexdigest()


def file_digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save(path, obj, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf8')
        if replace:
            tmp.replace(path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def table(path, rows, fields=()):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys([*fields, *(k for row in rows for k in row)]))
    with path.open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: compact(v) if isinstance(v, (dict, list, tuple)) else v for k,v in row.items()})


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def version():
    import subprocess
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    return dict(commit=git('rev-parse','HEAD'), changes=digest(git('diff','HEAD')),
                agent=digest({str(p.relative_to(ROOT)):file_digest(p) for p in HERE.parent.rglob('*')
                              if p.is_file() and p.suffix in ('.py','.txt','.json') and not p.name.endswith('.local.json')}))
