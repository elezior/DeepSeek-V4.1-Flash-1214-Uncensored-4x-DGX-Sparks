#!/usr/bin/env python3
"""Turn a copy of the 4-Spark DeepSeek-V4.1-Flash-1017 TensorFold recipe into the 1214 one with a local uncensoring
sidecar. Edits the copy's scripts/config.sh and scripts/prepare.sh in place (keeps a .orig of each); safe to run
twice: an edit already in place is skipped.

  config.sh   ABLIT_ID and ABLIT_SIDECAR can be set from local.sh; ABLIT_LOCAL (the sidecar is a local file);
              KIT_SUFFIX (a kit folder of its own)
  prepare.sh  with ABLIT_LOCAL=1 the sidecar is checked on disk instead of downloaded; its containers use at most
              PREP_CPUS CPUs

  apply_1214.py <the recipe copy's folder>
"""
import pathlib
import re
import shutil
import sys

LOCAL_BRANCH = (
    '  if [[ "$ABLIT_LOCAL" == 1 ]]; then\n'
    '    [[ -f "$HF_CACHE/hub/models--${ABLIT_ID//\\//--}/snapshots/$ABLIT_REVISION/$ABLIT_SIDECAR" ]] ||\n'
    '      die "ABLIT_LOCAL=1: no overlay at $HF_CACHE/hub/models--${ABLIT_ID//\\//--}/snapshots/$ABLIT_REVISION/$ABLIT_SIDECAR"\n'
    '    log "Local overlay $ABLIT_SIDECAR ($ABLIT_ID @ ${ABLIT_REVISION:0:8}, made on this Spark; nothing downloaded)"\n'
    '  else\n')


def config(s):
    if 'ABLIT_LOCAL="${ABLIT_LOCAL:-0}"' in s:
        return s, 'already done'
    s, a = re.subn(r'^ABLIT_ID=(\S+)$', r'ABLIT_ID="${ABLIT_ID:-\1}"', s, count=1, flags=re.M)
    s, b = re.subn(r'^ABLIT_SIDECAR=(\S+)$',
                   'ABLIT_SIDECAR="${ABLIT_SIDECAR:-\\1}"\n'
                   '# (1214 copy) ABLIT_LOCAL=1: the overlay is a file made here, already in the hub layout: nothing is downloaded\n'
                   'ABLIT_LOCAL="${ABLIT_LOCAL:-0}"', s, count=1, flags=re.M)
    s, c = re.subn(r'^(KIT_SUB="tensorfold-dsv41/kit-\$\{KIT_REF:0:8\})"$',
                   r'\1${KIT_SUFFIX:-}"   # (1214 copy) a kit folder of its own', s, count=1, flags=re.M)
    if (a, b, c) != (1, 1, 1):
        sys.exit(f'scripts/config.sh: not the expected recipe (ABLIT_ID {a}, ABLIT_SIDECAR {b}, KIT_SUB {c})')
    return s, 'edited'


def prepare(s):
    if 'if [[ "$ABLIT_LOCAL" == 1 ]]' in s:
        return s, 'already done'
    lines = s.split('\n')
    warn = [i for i, l in enumerate(lines) if l.startswith('  warn "ABLIT=1: $ABLIT_ID is gated.')]
    died = [i for i, l in enumerate(lines) if l.startswith('    die "$ABLIT_ID: the download failed')]
    hf = [i for i, l in enumerate(lines) if l.startswith('in_hf() { docker run --rm --network none --user')]
    if not (len(warn) == len(died) == len(hf) == 1 and warn[0] < died[0]):
        sys.exit('scripts/prepare.sh: not the expected recipe (its ABLIT download block or in_hf not found once)')
    lines[hf[0]] = lines[hf[0]].replace('--network none --user', '--network none --cpus="${PREP_CPUS:-8}" --user', 1)
    lines.insert(died[0] + 1, '  fi')
    lines[warn[0]:warn[0]] = LOCAL_BRANCH.rstrip('\n').split('\n')
    return '\n'.join(lines), 'edited'


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = pathlib.Path(sys.argv[1])
    for rel, edit in (('scripts/config.sh', config), ('scripts/prepare.sh', prepare)):
        p = root / rel
        new, what = edit(p.read_text())
        if what == 'edited':
            shutil.copy2(p, p.with_name(p.name + '.orig'))
            p.write_text(new)
        print(f'{rel}: {what}')


if __name__ == '__main__':
    main()
