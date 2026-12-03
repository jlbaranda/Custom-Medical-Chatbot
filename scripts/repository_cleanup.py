"""Conservative repository maintenance. Preview by default; never delete data.

Only explicit late patch artifacts may be archived, and only if untracked.
Older installers, test fixtures, corpus data and models are never moved.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BEGIN = '# BEGIN medical-chatbot release hygiene'
END = '# END medical-chatbot release hygiene'
IGNORE = '''# BEGIN medical-chatbot release hygiene
# Local generated corpus/index/usage/evaluation files (not source fixtures).
/data/raw/*
!/data/raw/.gitkeep
/data/discovery/**
!/data/discovery/.gitkeep
/data/documents/**
!/data/documents/.gitkeep
/data/chunks/*
!/data/chunks/.gitkeep
/data/logs/*
!/data/logs/.gitkeep
/data/index/
/data/evaluation/
/data/api_usage/
/data/models/
/models/
# Credentials and machine-specific state.
.env
.env.*
!.env.example
!.env.template
.venv/
__pycache__/
*.py[cod]
.pytest_cache/
.idea/
*.bak
# Late one-time delivery artifacts (not historical installer test fixtures).
/_step68_payload/
/_step69_payload/
/_step610_payload/
/_step611_payload/
/_step612_payload/
/_step613_payload/
/_step613b_payload/
/_step613c_payload/
/_step613cd_payload/
/_step613efg_payload/
/medical_chatbot_*.zip
/STEP6_8_README.md
/STEP6_9_README.md
/STEP6_10_README.md
/STEP6_11_README.md
/STEP6_12_README.md
/STEP6_13_README.md
/STEP6_13B_README.md
/STEP6_13C_README.md
/STEP6_13CD_README.md
/STEP6_13EFG_README.md
# END medical-chatbot release hygiene
'''
LATE = ('68', '69', '610', '611', '612', '613', '613b', '613c', '613cd', '613efg')
DELIVERY_DOCS = tuple(f'STEP6_{x}_README.md' for x in ('8','9','10','11','12','13','13B','13C','13CD','13EFG'))
# Do not archive apply_step*.py: historical tests may import them and users
# may still need rollback. Preserve every .bak and step65_payload as well.
# Only late delivery README and ZIP copies are safe to move automatically.
# Payload directories are ignored, but left in place for rollback.


def git_paths(root, *args):
    result = subprocess.run(['git', '-C', str(root), *args], check=True, stdout=subprocess.PIPE)
    return set(result.stdout.decode('utf-8', errors='surrogateescape').rstrip('\0').split('\0')) - {''}


def update_ignore(root):
    path = root / '.gitignore'
    if path.is_symlink():
        raise ValueError('Refusing to modify a symlink .gitignore')
    original = path.read_bytes() if path.exists() else b''
    if BEGIN.encode() in original or END.encode() in original:
        if original.count(BEGIN.encode()) == original.count(END.encode()) == 1 and IGNORE.strip().encode() in original.replace(b'\r\n', b'\n'):
            return False
        raise ValueError('Existing release hygiene block differs; merge it manually.')
    with path.open('ab') as f:
        f.write((b'\n\n' if original and not original.endswith(b'\n\n') else b'') + IGNORE.encode())
    return True


def archive_candidates(root, tracked):
    for p in sorted(root.iterdir()):
        if (p.name in DELIVERY_DOCS or re.fullmatch(r'medical_chatbot_[A-Za-z0-9_.-]+\.zip', p.name)) and p.is_file() and not p.is_symlink() and p.name not in tracked:
            yield p


def generated(path):
    # Only report; no git rm is performed by this tool.
    if path.endswith('/.gitkeep'):
        return False
    return path.startswith(('data/raw/', 'data/discovery/', 'data/documents/', 'data/chunks/', 'data/logs/', 'data/index/', 'data/evaluation/', 'data/api_usage/', 'data/models/', 'models/'))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--apply-ignore', action='store_true', help='append the release ignore block, preserving existing rules')
    ap.add_argument('--archive-patches', action='store_true', help='move untracked late delivery README/ZIP files to a new sibling directory; keep rollback files')
    args = ap.parse_args()
    root = ROOT.resolve()
    if subprocess.run(['git','-C',str(root),'rev-parse','--show-toplevel'],check=True,stdout=subprocess.PIPE,text=True).stdout.strip().replace('\\','/').casefold() != root.as_posix().casefold():
        ap.error('Run from the root of the intended Git checkout.')
    tracked = git_paths(root, 'ls-files','-z')
    print('Tracked generated files (review; no automatic removal):')
    files = sorted(p for p in tracked if generated(p))
    for p in files[:60]: print('  '+p)
    print(f'  Total: {len(files)}')
    print('Tracked files matching current ignore rules (review, do not mass-untrack):')
    ignored = sorted(git_paths(root,'ls-files','-ci','--exclude-standard','-z'))
    for p in ignored[:60]: print('  '+p)
    print(f'  Total: {len(ignored)}')
    candidates = list(archive_candidates(root, tracked))
    print('Untracked delivery copies eligible for archive:')
    for p in candidates: print('  '+p.name)
    print('All models, indices, data, backups, installer scripts, payloads and test fixtures remain untouched.')
    if args.apply_ignore:
        print('Ignore block appended.' if update_ignore(root) else 'Ignore block already present.')
    else:
        print('Preview: use --apply-ignore to append rules.')
    if args.archive_patches and candidates:
        dest = root.parent / (root.name + '-delivery-archive-' + datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
        dest.mkdir(exist_ok=False)
        for p in candidates:
            shutil.move(str(p), str(dest / p.name))
        print('Archived delivery copies to: '+str(dest))
    else:
        print('No delivery files moved.' if not args.archive_patches else 'No eligible delivery copies.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
