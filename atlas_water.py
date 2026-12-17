"""Aqueous one-electron oxidation, D radical cation / neutral D, V vs SHE.

Exact matches return their cited values. Other eligible molecules are screened
by the mean of two ridge models with electronic and structural descriptors.
No pH correction, speciation, cross-solvent conversion or legacy fallback.
"""
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
from functools import lru_cache
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

_SHA256 = 'fe3a305198dcf4f41a9eae34e00b5a4e803245276f261c785e38e13a06987675'
_TIMEOUT = 12
_SLOT = threading.BoundedSemaphore(1)


@lru_cache(maxsize=1)
def _weights():
    text = Path(__file__).with_suffix('.json').read_text(encoding='utf-8')
    if hashlib.sha256(text.encode()).hexdigest() != _SHA256:
        raise ValueError('Aqueous weight checksum mismatch')
    return json.loads(text)


def _guard(mol):
    if not mol or not mol.GetNumAtoms():
        return 'Invalid SMILES'
    if len(Chem.GetMolFrags(mol)) != 1:
        return 'Enter a single species without counterions'
    if Chem.GetFormalCharge(mol) or any(a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return 'Only neutral closed-shell donors are supported'
    if not any(a.GetIsAromatic() for a in mol.GetAtoms()):
        return 'Outside the aromatic donor library'
    if not 5 <= mol.GetNumHeavyAtoms() <= 38 or any(
            a.GetAtomicNum() not in (1, 6, 7, 8, 9, 16, 17, 35, 53) for a in mol.GetAtoms()):
        return 'Size or element outside the supported range'
    return ''


def _fingerprint(mol):
    if hasattr(AllChem, 'GetMorganGenerator'):
        fp = AllChem.GetMorganGenerator(radius=2, fpSize=2048).GetFingerprint(mol)
    else:
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048)
    return set(fp.GetOnBits())


def predict(smiles):
    """Return value, provenance and calibration metadata. None means withheld."""
    out = dict(value=None, source='withheld', domain='withheld', reason='',
               medium='water', reference='SHE', unit='V', observed=None,
               smiles=None, max_similarity=None, scaffold_seen=None, nearest=None,
               abs_error_90pct_V=None, scaffold_holdout_MAE_V=None)
    try:
        if not isinstance(smiles, str) or not 1 <= len(smiles.strip()) <= 512:
            return dict(out, reason='Expected a SMILES string of 1 to 512 characters')
        sm = smiles.strip()
        if not sm.isascii() or any(c.isspace() for c in sm) or '\x00' in sm:
            return dict(out, reason='Enter SMILES without an identifier or annotation')
        mol = Chem.MolFromSmiles(sm)
        reason = _guard(mol)
        if reason:
            return dict(out, reason=reason)
        for atom in mol.GetAtoms():
            atom.SetAtomMapNum(0)
        sm = Chem.MolToSmiles(Chem.RemoveHs(mol))
        out['smiles'] = sm
        fp = _fingerprint(mol)
        scaffold = MurckoScaffold.MurckoScaffoldSmiles(smiles=sm)
    except Exception:
        return dict(out, reason='Unable to interpret molecular structure')
    try:
        w = _weights()
        similarity = [len(fp.intersection(f)) / len(fp.union(f)) for f in w['fps']]
        peak = max(similarity)
        out.update(max_similarity=round(peak, 4), scaffold_seen=scaffold in w['scaffolds'],
                   nearest=w['library'][similarity.index(peak)]['name'])
        for rec in w['library']:
            if sm == rec['smiles']:
                return dict(out, domain='catalog', source='literature',
                            value=rec['V'], observed=rec.copy())
    except Exception:
        return dict(out, reason='Aqueous model data unavailable or inconsistent')
    if not out['scaffold_seen'] or peak < 0.45:
        return dict(out, domain='outside',
                    reason='Unseen scaffold or Morgan similarity below 0.45')
    try:
        value = _estimate(sm)
    except subprocess.TimeoutExpired:
        return dict(out, reason='Aqueous model timed out')
    except BlockingIOError:
        return dict(out, reason='Aqueous model busy. Please retry')
    except Exception:
        return dict(out, reason='Electronic descriptor calculation unavailable')
    return dict(out, domain='screening', source='model', value=value,
                abs_error_90pct_V=w['q90'], scaffold_holdout_MAE_V=w['mae'])


@lru_cache(maxsize=256)
def _estimate(sm):
    # Only successful model values are cached. A failed native calculation
    # cannot crash the web process or silently expose a stale prediction.
    if not _SLOT.acquire(timeout=3):
        raise BlockingIOError
    try:
        env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                   MKL_NUM_THREADS='1', BLIS_NUM_THREADS='1', OMP_THREAD_LIMIT='1')
        task = subprocess.run([sys.executable, str(Path(__file__).resolve()), '--worker'],
                              input=sm, text=True, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=_TIMEOUT, env=env, check=True)
        value = float(task.stdout.strip().splitlines()[-1])
        if not math.isfinite(value):
            raise ValueError('Nonfinite estimate')
        return round(value, 4)
    finally:
        _SLOT.release()


def _calculate(sm):
    import numpy as np
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from tblite.interface import Calculator

    mol = Chem.MolFromSmiles(sm)
    if _guard(mol):
        raise ValueError('Unsupported structure')
    h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed, params.numThreads = 913773, 1
    ids = list(AllChem.EmbedMultipleConfs(h, numConfs=6, params=params))
    mm = AllChem.MMFFOptimizeMoleculeConfs(h, numThreads=1, maxIters=900, mmffVariant='MMFF94s')
    best = min((j for j in ids if mm[j][0] == 0), key=lambda j: mm[j][1])
    z = np.array([a.GetAtomicNum() for a in h.GetAtoms()])
    xyz = h.GetConformer(best).GetPositions() / 0.529177210903

    def calc(method, charge, water=False):
        c = Calculator(method + '-xTB', z, xyz, charge=float(charge), uhf=charge)
        c.set('verbosity', 0)
        c.set('accuracy', 0.3)
        c.set('max-iter', 400)
        if water:
            c.add('alpb-solvation', 'water')
        return c.singlepoint()

    ev = 27.211386246
    f = dict(NH=rdMolDescriptors.CalcNumHBD(mol), N=(z == 7).sum(), O=(z == 8).sum(),
             arN=sum(a.GetIsAromatic() and a.GetAtomicNum() == 7 for a in mol.GetAtoms()),
             heavy=mol.GetNumHeavyAtoms(), tpsa=rdMolDescriptors.CalcTPSA(mol),
             rings=rdMolDescriptors.CalcNumAromaticRings(mol), logp=Descriptors.MolLogP(mol))
    for method, key in [('GFN2', 'g'), ('IPEA1', 'i'), ('GFN1', 'o')]:
        n, r = calc(method, 0), calc(method, 1)
        e = n.get('orbital-energies') * ev
        k = int(np.sum(n.get('orbital-occupations') > 1))
        f[key+'h'] = -e[k-1]
        f[key+'gap'] = e[k-1] - e[k-2]
        f[key+'ip'] = (r.get('energy') - n.get('energy')) * ev
        if key == 'g':
            dq = r.get('charges') - n.get('charges')
            f.update(loc=dq@dq, qn=dq[z == 7].sum(), qo=dq[z == 8].sum(),
                     dip=np.linalg.norm(n.get('dipole')))
            f['sol'] = (calc(method, 1, True).get('energy') -
                        calc(method, 0, True).get('energy')) * ev - f['gip']
    fits = _weights()['fits']
    estimates = []
    for fit in fits:
        x = np.array([f[c] for c in fit['features']])
        if any(fit['a']) or not np.isfinite(x).all():
            raise ValueError('Invalid model or electronic descriptors')
        estimates.append(fit['b'] + ((x - fit['mu']) / fit['sd']) @ fit['w'])
    return float(np.mean(estimates))


if __name__ == '__main__' and sys.argv[1:] == ['--worker']:
    print(_calculate(sys.stdin.read(513)))
