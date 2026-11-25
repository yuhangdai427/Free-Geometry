"""Download the public model weights from Hugging Face and check them against the sha256 of the files used for the paper.

  python scripts/fetch_weights.py [--weights DIR] [--models vggt,da3,vggt_omega,pi3,dvlt]   (default: all)

Layout written to DIR (default ./weights, or env FG_WEIGHTS), as the run scripts expect:
  VGGT-1B/{model.pt,config.json}  Pi3/{model.safetensors,config.json}  DVLT/{model.safetensors,config.json}
  VGGT-Omega/vggt_omega_1b_416_reproduce.pt
DA3-GIANT-1.1 is loaded by DVLT through its Hugging Face id, so it goes into the Hugging Face cache (HF_HOME) instead.
The VGGT-Omega repository is gated: accept its licence on Hugging Face and log in (`hf auth login`) first."""

import argparse
import hashlib
import os
import shutil
import sys

from huggingface_hub import hf_hub_download

SHA = {  # sha256 of the weight files used for the paper's results (equal to the Hugging Face LFS hashes)
    'VGGT-1B/model.pt': 'd15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0',
    'VGGT-Omega/vggt_omega_1b_416_reproduce.pt': 'e900833330eb0e570e10543e6108d0dd704fa7c8dbc32738a645987875298896',
    'Pi3/model.safetensors': '33580e4702ac671558aedeab1148fd08118f7ce45bdbeb99f3e3cf340062875d',
    'DVLT/model.safetensors': '87aac651e77e381eea02c40c14985d196edfb0d4a1c2d4197acb50ef18776eb5',
    'DA3-GIANT-1.1/model.safetensors': '1e47a08338ca73a6d6a21d37fd060b26b993b672bc6ddf6295fe474df2592001',
}
REPO = {
    'VGGT-1B': 'facebook/VGGT-1B',
    'VGGT-Omega': 'facebook/VGGT-Omega',
    'Pi3': 'yyfz233/Pi3',
    'DVLT': 'nvidia/dvlt',
    'DA3-GIANT-1.1': 'depth-anything/DA3-GIANT-1.1',
}
KEY = {
    'vggt': 'VGGT-1B',
    'da3': 'DA3-GIANT-1.1',
    'vggt_omega': 'VGGT-Omega',
    'pi3': 'Pi3',
    'dvlt': 'DVLT',
}  # --model names of the run scripts
CONFIG = ('VGGT-1B', 'Pi3', 'DVLT')  # repositories whose config.json DVLT's loaders read next to the weights


def sha256(p):
    """sha256 hex digest of the file ``p``."""
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def check(rel, path, want, remove_on_mismatch=False):
    """Stop unless ``path`` has the sha256 ``want``. With ``remove_on_mismatch`` (our copy in the weights folder) the
    file is deleted first, so that the next run downloads it again."""
    got = sha256(path)
    print(rel, 'OK' if got == want else f'SHA256 MISMATCH {got}', flush=True)
    if got != want:
        if remove_on_mismatch:
            os.remove(path)
        sys.exit(
            f'{rel}: not the file used for the paper'
            + (' (removed; run the script again)' if remove_on_mismatch else f' ({path})')
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        '--weights',
        default=os.environ.get(
            'FG_WEIGHTS', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'weights')
        ),
    )
    ap.add_argument(
        '--models',
        default=','.join(KEY),
        help='comma list of ' + ','.join(KEY) + ' (repository names such as VGGT-1B also work)',
    )
    a = ap.parse_args()
    which = [KEY.get(m, m) for m in a.models.split(',')]
    bad = [m for m in which if m not in REPO]
    if bad:
        sys.exit(f'unknown model {bad}; choose from {list(KEY)}')
    for rel, want in SHA.items():
        d, fn = rel.split('/')
        if d not in which:
            continue
        if d == 'DA3-GIANT-1.1':
            hf_hub_download(REPO[d], 'config.json')
            check(rel + ' (Hugging Face cache)', hf_hub_download(REPO[d], fn), want)
            continue
        dst = os.path.join(a.weights, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if d in CONFIG:
            shutil.copy(hf_hub_download(REPO[d], 'config.json'), os.path.join(a.weights, d, 'config.json'))
        if not os.path.exists(dst):
            print('downloading', REPO[d], fn, flush=True)
            shutil.copy(hf_hub_download(REPO[d], fn), dst)
        check(rel, dst, want, remove_on_mismatch=True)


if __name__ == '__main__':
    main()
