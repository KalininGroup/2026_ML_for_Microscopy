"""Isolated TEM-column instrument for challenge 2.4 (PK_CODE_2_4): evaluator boundary, sentinel and gated oracle.

Three kinds of process take part in an episode:

* **oracle worker** - for the synthetic sentinel, ``python -I -B -m mic_agent.column_instrument --oracle-worker``; for
  the pinned EDMORE practice backend, a separate isolated venv Python running ``-I -B -c`` with the worker bootstrap sent
  over stdin. Owns the hidden column. Its command line is constant; level, seed, split and backend arrive in frames on
  stdin.
* **evaluator / supervisor** - owns ``ColumnInstrument``: the private seed manifest, the public command ledger, the
  acquisition cap, sealing and scoring. Under ``run_episode`` this is the ``EvaluatorSession`` child.
* **policy** - for every scored run, a fresh ``python -I -B`` process inside its own ``bubblewrap`` namespaces, started
  by :func:`run_isolated_column_policy`. Under ``run_episode`` it is the runner's own process and is not isolated.

Everything between them is length-prefixed JSON plus raw numeric array bytes (no pickle, no callbacks, no NaN or
infinity in either direction). The public state is rebuilt from the commands and the public geometry is this module's
own table, never a copy of what the oracle says. Truth leaves the oracle worker only in its last frame, after which the
worker exits; nothing can be acquired with the truth in hand.

``ENABLED_BACKENDS`` stays ``{'fake_sentinel'}`` by default. Opening ``PRACTICE_BACKEND`` (``'pinned_oracle'``) requires
an explicit :class:`PinnedOracleConfig` (separate virtual environment per rule L-3, pinned EDMORE commit and SHA-256
verification of every runtime file). Direct evaluator-side ``SubprocessOracleBridge`` / ``ColumnInstrument`` calls run
trusted evaluator code only; scored policy execution **must** go through :func:`run_isolated_column_policy`, which
additionally enforces **Gate G1** (:class:`GateG1Approval` matching ``policy_sha256`` and ``entrypoint`` before any
worker starts).

**Scored runs must use** :func:`run_isolated_column_policy`. The generic ``EvaluatorSession`` / ``run_episode`` route
cannot isolate policy code, writes the episode seed into its log header (in 2.4 the seed determines the column) and has
no action that submits estimates, so every run through it scores zero. Use it only for interface checks.

What the policy sandbox gives: new user, PID, mount, network, IPC and UTS namespaces; a file system with only the
system libraries, the interpreter and, from the virtual environment, only the packages in ``POLICY_ALLOWED_PACKAGES``
(read-only; every other entry of a package directory does not exist there, whatever its name); three private
directories; no repository, home directory, host ``/proc`` or host ``/dev/shm``. Killing the namespace's first process
makes the kernel kill everything in it, including processes that called ``setsid()``. Start-up fails closed if any of
this cannot be set up or verified.

What the sandbox does not give:

* **Protection from a policy that carries its own oracle.** No process boundary can stop a policy that embeds a copy
  of a public column generator from enumerating a small practice ID block against a frame it acquired. Therefore
  running ``PRACTICE_BACKEND`` enforces **Gate G1**: a human reviews the source of every scored policy and passes
  :class:`GateG1Approval` verified against ``IsolatedColumnResult.policy_sha256``, or column IDs go through a keyed
  mapping that cannot be enumerated.
* A seccomp filter, CPU or memory limits, or protection from kernel bugs.
* Hidden path *names*: those of the bind mounts stay readable in the sandbox's ``/proc/self/mountinfo``. What they
  name is not reachable.
* A sandbox for the oracle worker. It is trusted evaluator code that never receives policy code, only validated
  numbers, and runs in its own isolated virtual environment (rule L-3).

``MIC_BENCH_SALT`` is refused on every route: it re-keys seeds, and the column IDs of a manifest are explicit.
"""
from __future__ import annotations

import glob
import hashlib
import hmac
import importlib.machinery
import importlib.util
import inspect
import json
import keyword
import math
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import time
import weakref
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .evaluator import EpisodeClosed
from .instrument import ActionError, ActionSpec, Instrument, Observation
from .tasks import Task

# ---------------------------------------------------------------- public column description
LENSES = ('c1_lens', 'c2_lens', 'c3_lens', 'mini_condenser', 'objective_lens', 'diffraction_lens',
          'intermediate_lens', 'projector_lens_1', 'projector_lens_2')
DEFLECTORS = ('gun_deflector', 'beam_deflector_upper', 'beam_deflector_lower', 'image_deflector_upper',
              'image_deflector_lower')
_LENS_PARAMS = ('z_mm', 'half_width_mm', 'gain')
_DEFLECTOR_PARAMS = ('z_mm', 'gain_mT_per_unit', 'rotation_deg')


def _hidden_parameters(lenses, deflectors, apertures=(), hysteresis=False) -> dict[str, tuple[str, ...]]:
    lens_params = _LENS_PARAMS + (('hysteresis',) if hysteresis else ())
    return {**{n: lens_params for n in lenses}, **{n: _DEFLECTOR_PARAMS for n in deflectors},
            **{n: ('z_mm',) for n in apertures}}


# Names only: what must be estimated at each level (18 / 33 / 52 scalars).
HIDDEN_PARAMETERS = {
    'L1': _hidden_parameters(LENSES[5:], DEFLECTORS[3:]),
    'L2': _hidden_parameters(LENSES[2:], DEFLECTORS[1:]),
    'L3': _hidden_parameters(LENSES, DEFLECTORS, ('c2_aperture',), hysteresis=True),
}
LEVELS = tuple(HIDDEN_PARAMETERS)
# Public design values (mm from the source, mT per command unit, degrees).
NOMINAL_GEOMETRY = {
    **{n: {'z_mm': z, 'half_width_mm': a, 'gain': 1.0} for n, z, a in zip(
        LENSES, (537.8, 634.5, 734.9, 870.9, 900.0, 1061.3, 1154.2, 1200.0, 1277.3),
        (8.0, 8.0, 8.0, 2.5, 2.0, 5.0, 5.0, 5.0, 5.0))},
    **{n: {'z_mm': z, 'gain_mT_per_unit': 0.1, 'rotation_deg': 0.0} for n, z in zip(
        DEFLECTORS, (337.7, 814.8, 842.3, 950.4, 993.3))},
    'c2_aperture': {'z_mm': 656.94},
}
LENS_RANGE, DEFLECTOR_RANGE, HT_RANGE_V = (0.0, 2.0), (-10.0, 10.0), (-20.0, 20.0)
EXPOSURE_RANGE_S, BINNINGS, CAMERA_PX = (1e-4, 1.0), (1, 2, 4, 8, 16), 4096
DEFAULT_MAX_ACQUISITIONS, ACQUISITION_CEILING = 112, 3000
MIN_QUALITY_COUNTS = 100          # fewer counts than this: quality_ok is False (the frame is charged all the same)
DEFAULT_EXPOSURE_S, S1_EXPOSURE_S = 0.01, 0.0025
FROZEN_L1_ARMS = (
    'nominal_design',
    'linear_one_step',
    'gauss_newton_fixed_sweep',
    'gauss_newton_static_fisher_order',
    'gauss_newton_active_d_optimal',
    'gauss_newton_active_a_optimal',
    'hybrid_gn_ml_residual',
)
DEFAULT_MAX_ACQUISITIONS_BY_LEVEL: dict[str, int] = {'L1': 112, 'L2': 140, 'L3': 150}
FROZEN_L2_ARMS = ('nominal_design', 'l2_rk4_fixed_sweep', 'l2_rk4_static_fisher')
FROZEN_L3_ARMS = ('nominal_design', 'l3_rk4_fixed_sweep', 'l3_rk4_static_fisher')
FROZEN_ARMS_BY_LEVEL: dict[str, tuple[str, ...]] = {'L1': FROZEN_L1_ARMS, 'L2': FROZEN_L2_ARMS, 'L3': FROZEN_L3_ARMS}


# ---------------------------------------------------------------- errors
class ColumnManifestError(ValueError):
    """The requested column is not released by the private manifest. The message never names the seed."""


class ColumnCacheError(RuntimeError):
    """A Numba cache directory is not provably new and empty."""


class ColumnBridgeError(RuntimeError):
    """An isolated worker could not be started or broke the protocol. Never carries worker text."""


class ColumnOracleError(RuntimeError):
    """The oracle worker reported a failure of one request. Carries a fixed code only."""


class ColumnIntegrityError(RuntimeError):
    """Acquisition accounting or isolation can no longer be trusted; the episode is void and cannot be scored."""


class ColumnEpisodeClosed(EpisodeClosed):
    """The column episode is sealed or was terminated."""


class ColumnTruthLocked(RuntimeError):
    """Hidden truth was requested before the episode was closed."""


# ---------------------------------------------------------------- manifest and seed gate
BURNED_SEEDS, QUARANTINED_SEEDS, PROTECTED_FROM = range(0, 5), range(5, 10), 1000
PRACTICE_BLOCKS = {
    level: {'design_dev': range(base + 10, base + 20), 'calibration_dev': range(base + 20, base + 30),
            'internal_holdback': range(base + 30, base + 50)}
    for level, base in (('L1', 0), ('L2', 100), ('L3', 200))}
SENTINEL_BACKEND, PRACTICE_BACKEND = 'fake_sentinel', 'pinned_oracle'
ENABLED_BACKENDS = frozenset({SENTINEL_BACKEND})     # default stays sentinel-only unless verified config + G1 supplied
PINNED_EDMORE_COMMIT = '82263a15a1d7be477c970e7fa24680b154ec2aea'
PINNED_EDMORE_FILES: dict[str, str] = {
    'vendor/emtwin/edmore_emtwin.py': '6c5f2f051021a57bd396403c24f0f73e40d65973b111309cea8060f4cb2de0c9',
    'vendor/emtwin/emtwin/__init__.py': '1143a2861c20307e944e544f545d00e19b49e156dbcf9cf387ac9eb83d78b4f3',
    'vendor/emtwin/emtwin/MicroscopeBuilder.py': 'de46cf9d3ed8c1ae5f3e803963fff9d2375ead87001fd38b333ff31b4dbdc010',
    'vendor/emtwin/emtwin/RaySim.py': 'f533667f99ab2771c36bec2e60b5412ec01e2314004147b1929158c7c89694f8',
    'vendor/emtwin/emtwin/aberrations.py': '19dcc1ab7e606e329234cb2ff3b29b7e53a8f1a999923ac271bcda64051e358a',
    'vendor/talos-twin/nexus/titan_3217_tem.yaml': '88da28edacda3bec0df09eca5f6e8655e2fc63de627e89bac3b1ae98579cfed5',
    'vendor/talos-twin/tem_twin3/__init__.py': 'bc7550c9303dc7eccb18b73947d21cdbe8e00910f4f50ed532eeaa0503a53ddc',
    'vendor/talos-twin/tem_twin3/edmore_emtwin.py': 'a44d3d8394864b0ee380f1199e8cb6139faf27cab0513906d6a6b9a60c9715b6',
    'vendor/talos-twin/tem_twin3/column_oracle/__init__.py': '433b696cefb17149cec501bba56dad06eabccb66a49ec0266aecd5ddd33a2e6c',
    'vendor/talos-twin/tem_twin3/column_oracle/oracle.py': 'fe54f296303e351dd9213be831b333cbbfed95e74add488b9fd3f43f4db4860f',
    'vendor/talos-twin/tem_twin3/column_oracle/score.py': 'acab8f3db361af3c9305c373eb719884c1d94d052e8027294b7a0e8e2885b4f6',
}
PINNED_ORACLE_LOADER = (
    'import sys;b=sys.stdin.buffer;'
    'exec(compile(b.read(int.from_bytes(b.read(4),"big")),"<oracle-boot>","exec"))'
)
# Misbehaviours a synthetic manifest can ask the sentinel for (tests of this module's own defences).
SENTINEL_FAULTS = ('raise_on_start', 'raise_on_command', 'raise_on_acquire', 'ghost_frame_on_command',
                   'ghost_frame_on_acquire', 'direction_drift', 'malformed_image', 'hang_on_acquire')


@dataclass(frozen=True)
class PinnedOracleConfig:
    """Explicit isolated environment and pinned EDMORE checkout required to run ``PRACTICE_BACKEND``.

    Both host paths stay out of ``repr``. No bypass option exists.
    """
    oracle_python: Path = field(repr=False)
    edmore_root: Path = field(repr=False)
    numba_num_threads: int = 8

    def __post_init__(self) -> None:
        if not isinstance(self.oracle_python, (str, Path)) or not str(self.oracle_python).strip():
            raise ColumnBridgeError('invalid pinned oracle configuration')
        if not isinstance(self.edmore_root, (str, Path)) or not str(self.edmore_root).strip():
            raise ColumnBridgeError('invalid pinned oracle configuration')
        object.__setattr__(self, 'oracle_python', Path(self.oracle_python))
        object.__setattr__(self, 'edmore_root', Path(self.edmore_root))
        if type(self.numba_num_threads) is not int or not 1 <= self.numba_num_threads <= 64:
            raise ColumnBridgeError('numba_num_threads must be an int from 1 to 64')


@dataclass(frozen=True)
class GateG1Approval:
    """Human Gate G1 review receipt binding exact policy source bytes and entrypoint for ``PRACTICE_BACKEND``."""
    approved_policy_sha256: str
    approved_entrypoint: str = 'policy'
    reviewer: str = ''
    approved_at: str = ''

    def __post_init__(self) -> None:
        if (not isinstance(self.approved_policy_sha256, str)
                or re.fullmatch(r'[0-9a-f]{64}', self.approved_policy_sha256) is None):
            raise ColumnBridgeError('Gate G1 approved_policy_sha256 must be a 64-character lowercase hex digest')
        if (not isinstance(self.approved_entrypoint, str) or not self.approved_entrypoint.isidentifier()
                or keyword.iskeyword(self.approved_entrypoint)):
            raise ColumnBridgeError('Gate G1 approved_entrypoint must be a valid identifier')
        if not isinstance(self.reviewer, str) or not self.reviewer.strip() or len(self.reviewer) > 120:
            raise ColumnBridgeError('Gate G1 reviewer must be a non-empty string')
        if not isinstance(self.approved_at, str) or not self.approved_at.strip() or len(self.approved_at) > 64:
            raise ColumnBridgeError('Gate G1 approved_at must be a non-empty timestamp string')


def _verify_gate_g1(gate_g1: Any, policy_sha256: str, entrypoint: str) -> None:
    if not isinstance(gate_g1, GateG1Approval):
        raise ColumnBridgeError('Gate G1 approval is required for pinned_oracle')
    if not hmac.compare_digest(policy_sha256, gate_g1.approved_policy_sha256):
        raise ColumnBridgeError('Gate G1 policy_sha256 mismatch')
    if entrypoint != gate_g1.approved_entrypoint:
        raise ColumnBridgeError('Gate G1 entrypoint mismatch')


def _verify_pinned_files(edmore_root: Path, expected_files: dict[str, str]) -> None:
    """Verify every pinned EDMORE file exists as a real regular file under ``edmore_root`` with exact SHA-256."""
    if not expected_files:
        raise ValueError('pinned EDMORE file table is empty')
    try:
        root = Path(os.path.realpath(edmore_root))
        if not root.is_dir():
            raise ValueError('pinned EDMORE root is missing')
        for rel, expected_sha in expected_files.items():
            if (not isinstance(rel, str) or not rel or rel.startswith('/') or '\\' in rel
                    or not isinstance(expected_sha, str) or re.fullmatch(r'[0-9a-f]{64}', expected_sha) is None):
                raise ValueError('pinned EDMORE file entry is malformed')
            parts = rel.split('/')
            if any(p in ('', '.', '..') for p in parts):
                raise ValueError('pinned EDMORE file path is malformed')
            cur = root
            for part in parts:
                cur = cur / part
                if cur.is_symlink():
                    raise ValueError('pinned EDMORE file must not traverse a symlink')
            if not cur.is_file():
                raise ValueError('pinned EDMORE file is missing')
            if not cur.resolve().is_relative_to(root):
                raise ValueError('pinned EDMORE file escapes root')
            digest = hashlib.sha256(cur.read_bytes()).hexdigest()
            if not hmac.compare_digest(digest, expected_sha):
                raise ValueError('pinned EDMORE file digest mismatch')
    except OSError:
        raise ValueError('pinned EDMORE file is missing or unreadable') from None


def validate_pinned_oracle_config(config: PinnedOracleConfig) -> tuple[str, str]:
    """Verify ``config`` enforces L-3 venv separation and pinned EDMORE commit/hashes.

    Returns ``(abs_oracle_python, real_edmore_root)``. Failures never expose host paths.
    """
    if not isinstance(config, PinnedOracleConfig):
        raise ColumnBridgeError('a PinnedOracleConfig is required')
    if not PINNED_EDMORE_FILES or re.fullmatch(r'[0-9a-f]{40}', PINNED_EDMORE_COMMIT) is None:
        raise ColumnBridgeError('pinned EDMORE verification table is malformed')
    py_abs = Path(os.path.abspath(str(config.oracle_python)))
    try:
        if (py_abs.parent.name != 'bin' or re.fullmatch(r'python[\d.]*', py_abs.name) is None
                or not py_abs.exists() or not py_abs.is_file() or not os.access(py_abs, os.X_OK)):
            raise ColumnBridgeError('oracle python path is invalid or not executable')
        if py_abs.parent.is_symlink():
            raise ColumnBridgeError('oracle python must live in a separate virtual environment')
        venv_dir = py_abs.parent.parent
        cfg_file = venv_dir / 'pyvenv.cfg'
        if cfg_file.is_symlink() or not cfg_file.is_file():
            raise ColumnBridgeError('oracle python must live in a separate virtual environment')
        cfg_text = cfg_file.read_text(encoding='utf-8', errors='replace')
    except OSError:
        raise ColumnBridgeError('oracle python environment is invalid or unreadable') from None
    if re.search(r'(?mi)^\s*include-system-site-packages\s*=\s*true\s*$', cfg_text):
        raise ColumnBridgeError('oracle virtual environment must not expose mic_agent')
    venv_real = os.path.realpath(venv_dir)
    if venv_real in (os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)):
        raise ColumnBridgeError('oracle python must live in a separate virtual environment')
    try:
        for pattern in _PACKAGE_DIRS:
            for pkg_dir in glob.glob(os.path.join(glob.escape(venv_real), pattern)):
                if not os.path.isdir(pkg_dir):
                    continue
                with os.scandir(pkg_dir) as entries:
                    for entry in entries:
                        name = entry.name
                        if (name in ('mic_agent', 'mic_agent.py')
                                or name.startswith(('mic_agent-', '__editable__.mic_agent',
                                                    '__editable___mic_agent'))):
                            raise ColumnBridgeError('oracle virtual environment must not expose mic_agent')
                        if name.endswith('.pth') and entry.is_file():
                            text = Path(entry.path).read_text(encoding='utf-8', errors='replace')
                            if 'mic_agent' in text:
                                raise ColumnBridgeError('oracle virtual environment must not expose mic_agent')
                            for raw_line in text.splitlines():
                                line = raw_line.strip()
                                if not line or line.startswith('#') or line.startswith(('import ', 'import\t')):
                                    continue
                                target = Path(line) if os.path.isabs(line) else Path(pkg_dir) / line
                                if (target / 'mic_agent').exists() or (target / 'mic_agent.py').exists():
                                    raise ColumnBridgeError('oracle virtual environment must not expose mic_agent')
    except OSError:
        raise ColumnBridgeError('oracle virtual environment metadata is unreadable') from None
    edmore_raw = Path(os.path.abspath(str(config.edmore_root)))
    try:
        if not edmore_raw.is_dir():
            raise ColumnBridgeError('pinned EDMORE root directory is missing')
        edmore_real = os.path.realpath(edmore_raw)
    except OSError:
        raise ColumnBridgeError('pinned EDMORE root directory is unreadable') from None
    git_env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}
    try:
        head_proc = subprocess.run(['git', '-C', edmore_real, 'rev-parse', 'HEAD'],
                                   capture_output=True, text=True, timeout=10, env=git_env)
    except (OSError, subprocess.SubprocessError):
        raise ColumnBridgeError('unable to verify pinned EDMORE commit') from None
    if head_proc.returncode != 0 or head_proc.stdout.strip() != PINNED_EDMORE_COMMIT:
        raise ColumnBridgeError('pinned EDMORE commit mismatch')
    try:
        status_proc = subprocess.run(
            ['git', '-C', edmore_real, 'status', '--porcelain', '--', *sorted(PINNED_EDMORE_FILES)],
            capture_output=True, text=True, timeout=10, env=git_env)
    except (OSError, subprocess.SubprocessError):
        raise ColumnBridgeError('unable to verify pinned EDMORE working tree status') from None
    if status_proc.returncode != 0 or status_proc.stdout.strip() != '':
        raise ColumnBridgeError('pinned EDMORE checkout has modified runtime files')
    try:
        _verify_pinned_files(Path(edmore_real), PINNED_EDMORE_FILES)
    except ValueError as exc:
        raise ColumnBridgeError(str(exc)) from None
    return str(py_abs), edmore_real


def _refuse_salt() -> None:
    """A salt would silently do nothing here (or be refused by accident), so a run that sets one must not start."""
    if os.environ.get('MIC_BENCH_SALT'):
        raise ColumnManifestError('MIC_BENCH_SALT is incompatible with explicit column IDs')


def _deny_seed(seed: Any) -> None:
    """Rules no manifest can override."""
    if type(seed) is not int:                 # refuses bool, float, str, None and numpy integers
        raise ColumnManifestError('column ID must be a plain int')
    if seed < 0 or seed >= PROTECTED_FROM or seed in BURNED_SEEDS or seed in QUARANTINED_SEEDS:
        raise ColumnManifestError('column ID is permanently denied')


@dataclass(frozen=True)
class ColumnSplitManifest:
    """Evaluator-private list of the columns one run may open. ``repr`` hides the IDs."""
    level: str
    split: str
    allowed_seeds: tuple[int, ...] = field(repr=False)
    backend: str = PRACTICE_BACKEND
    sentinel_faults: tuple[str, ...] = field(default=(), repr=False)

    def __post_init__(self) -> None:
        if self.level not in HIDDEN_PARAMETERS:
            raise ColumnManifestError('unknown level')
        if not isinstance(self.split, str) or not isinstance(self.allowed_seeds, (list, tuple, range)):
            raise ColumnManifestError('malformed manifest')
        object.__setattr__(self, 'allowed_seeds', tuple(self.allowed_seeds))
        object.__setattr__(self, 'sentinel_faults', tuple(self.sentinel_faults))
        if not self.allowed_seeds:
            raise ColumnManifestError('manifest releases no column')
        for seed in self.allowed_seeds:
            _deny_seed(seed)
        if self.backend == SENTINEL_BACKEND:
            if self.split != 'synthetic' or not set(self.sentinel_faults) <= set(SENTINEL_FAULTS):
                raise ColumnManifestError('malformed synthetic manifest')
        elif self.backend == PRACTICE_BACKEND:
            block = PRACTICE_BLOCKS[self.level].get(self.split)
            if block is None or self.sentinel_faults or any(s not in block for s in self.allowed_seeds):
                raise ColumnManifestError('manifest goes outside its practice reservation')
        else:
            raise ColumnManifestError('unknown backend')

    @classmethod
    def practice(cls, level: str, split: str) -> 'ColumnSplitManifest':
        """A whole reserved practice block. Validates IDs; the bridge still refuses to open its backend."""
        block = PRACTICE_BLOCKS.get(level, {}).get(split)
        if block is None:
            raise ColumnManifestError('unknown practice reservation')
        return cls(level, split, tuple(block))

    @classmethod
    def synthetic(cls, level: str, allowed_seeds, faults=()) -> 'ColumnSplitManifest':
        return cls(level, 'synthetic', allowed_seeds, SENTINEL_BACKEND, tuple(faults))

    @classmethod
    def from_json(cls, path: str | Path) -> 'ColumnSplitManifest':
        """Read a private manifest file; failures never quote the path or its content."""
        try:
            data = json.loads(Path(path).read_text(encoding='utf8'))
            return cls(**data)
        except ColumnManifestError:
            raise
        except Exception:
            raise ColumnManifestError('manifest file is missing or malformed') from None


def validate_column_seed(seed: Any, manifest: ColumnSplitManifest) -> int:
    """Return ``seed`` if ``manifest`` releases it; otherwise raise :class:`ColumnManifestError`."""
    _refuse_salt()
    if not isinstance(manifest, ColumnSplitManifest):
        raise ColumnManifestError('a private manifest is required')
    _deny_seed(seed)
    if seed not in manifest.allowed_seeds:
        raise ColumnManifestError('column ID is not released by the manifest')
    if manifest.backend != SENTINEL_BACKEND and seed not in PRACTICE_BLOCKS[manifest.level].get(manifest.split, ()):
        raise ColumnManifestError('column ID is outside its practice reservation')
    return seed


# ---------------------------------------------------------------- cold cache and private directories
_PREFIX = 'mic_column_'
_ALLOCATED: set[str] = set()      # every cache directory this process has handed out
TIMING_BUCKETS = ('compile_s', 'acquire_s', 'design_s', 'solve_s', 'wall_s', 'cpu_s')


_SHM, _MOUNTINFO = '/dev/shm', '/proc/self/mountinfo'


def _on_tmpfs(directory: str | Path) -> bool:
    """Whether the kernel's mount table says that ``directory`` is on a tmpfs and it is writable. Any doubt is a no."""
    path, best, fstype, device = os.path.realpath(directory), '', None, None
    try:
        with open(_MOUNTINFO, encoding='utf8') as table:
            for line in table:             # ID parent MAJOR:MINOR root MOUNT-POINT options [tags...] - FSTYPE ...
                mount, _, filesystem = line.partition(' - ')
                _, _, number, _, point = mount.split()[:5]
                # The deepest mount point holds the path; of several on one point, the last is the visible one.
                if (path == point or path.startswith(point.rstrip('/') + '/')) and len(point) >= len(best):
                    best, device, fstype = point, number, filesystem.split()[0]
        actual = os.stat(path).st_dev      # differs if the mount that was found is itself hidden under another
    except (OSError, IndexError, ValueError):
        return False
    return (fstype == 'tmpfs' and device == f'{os.major(actual)}:{os.minor(actual)}'
            and os.access(path, os.W_OK | os.X_OK))


def _scratch_root() -> str:
    """``/dev/shm``, if it is a verified tmpfs. There is no fallback to a disk."""
    if os.path.realpath(_SHM) != _SHM or not _on_tmpfs(_SHM):
        raise ColumnCacheError('no verified writable tmpfs for private worker directories')
    return _SHM


def _remove_tree(directory: str | Path) -> None:
    """Delete a private directory even if its owner took away its own permissions. Never follows a link."""
    for root, names, _ in os.walk(directory):     # top-down, so a directory is opened up before it is listed
        for name in names:
            path = os.path.join(root, name)
            if not os.path.islink(path):
                try:
                    os.chmod(path, 0o700)
                except OSError:
                    pass
    shutil.rmtree(directory, ignore_errors=True)


@dataclass
class ColdNumbaCache:
    """One new, empty, private cache directory for exactly one process, plus that process's timing buckets.

    ``cold_start_verified`` is False until the process that was given the directory has reported, before its first
    heavy import, that it was still empty. An empty directory at allocation time alone proves nothing about the start.
    ``tmpfs_verified`` is False until the allocator has found the directory on a writable tmpfs; no worker starts
    without it. ``path`` is a host path: it stays out of ``repr`` and out of every error message.
    """
    path: Path = field(repr=False)
    cold_start_verified: bool = False
    timings: dict[str, float] = field(default_factory=lambda: dict.fromkeys(TIMING_BUCKETS, 0.0))
    claimed: bool = False
    tmpfs_verified: bool = False

    def require_tmpfs(self) -> None:
        """Refuse a cache that was not verified at allocation, or whose directory is not on a tmpfs now."""
        if self.tmpfs_verified is not True or not _on_tmpfs(self.path):
            raise ColumnCacheError('cache directory is not on a verified tmpfs')

    def claim(self) -> Path:
        """Hand the directory to a process. Works once, and only while it is still empty."""
        if self.claimed:
            raise ColumnCacheError('cache directory was already used by another process')
        if self.path.is_symlink() or not self.path.is_dir() or list(self.path.iterdir()) != []:
            raise ColumnCacheError('cache directory is not empty')
        self.claimed = True
        return self.path

    def cleanup(self) -> None:
        _remove_tree(self.path)


def allocate_cold_numba_cache(base_dir: str | Path | None = None, *, _allow_non_tmpfs: bool = False) -> ColdNumbaCache:
    """Make a new private empty ``NUMBA_CACHE_DIR`` (mode 0700) and verify that it is empty and on a tmpfs.

    Call once per process, invocation, arm and column, before that process imports anything. The default place is
    ``/dev/shm``. An explicit ``base_dir`` must be on a writable tmpfs too, and may hold nothing except directories
    this function made, so a stale or shared cache is refused. :class:`ColumnCacheError` is raised otherwise.

    ``_allow_non_tmpfs`` is for unit tests of the directory rules only: the result has ``tmpfs_verified=False``, and
    no worker accepts it.
    """
    try:
        return _allocate_cache(base_dir, _allow_non_tmpfs)
    except OSError:                               # its text would quote a host path
        raise ColumnCacheError('cache directory could not be created') from None


def _allocate_cache(base_dir: str | Path | None, allow_non_tmpfs: bool) -> ColdNumbaCache:
    if base_dir is not None:
        base = Path(base_dir)
        if base.is_symlink() or (base.exists() and not base.is_dir()):
            raise ColumnCacheError('cache base is not a plain directory')
        existing = base.absolute()
        while not existing.exists():
            existing = existing.parent
        if not allow_non_tmpfs and not _on_tmpfs(existing):        # before anything is created there
            raise ColumnCacheError('cache base is not on a verified writable tmpfs')
        base.mkdir(mode=0o700, parents=True, exist_ok=True)
        if str(base.resolve()) in _ALLOCATED:
            raise ColumnCacheError('cache base is itself a cache directory that was already handed out')
        if any(str(p.resolve()) not in _ALLOCATED for p in base.iterdir()):
            raise ColumnCacheError('cache base is not empty')
    path = Path(tempfile.mkdtemp(prefix=_PREFIX + 'cache_', dir=_scratch_root() if base_dir is None else base_dir))
    path = path.resolve()
    if list(path.iterdir()) != []:
        raise ColumnCacheError('new cache directory is not empty')
    if not allow_non_tmpfs and not _on_tmpfs(path):
        _remove_tree(path)
        raise ColumnCacheError('new cache directory is not on a verified writable tmpfs')
    _ALLOCATED.add(str(path))
    return ColdNumbaCache(path, tmpfs_verified=not allow_non_tmpfs)


def _clean_env(home: str, tmp: str, cache: str) -> dict[str, str]:
    """Built from nothing, so no token, proxy, path or salt of the parent can be inherited."""
    return {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': home, 'TMPDIR': tmp, 'NUMBA_CACHE_DIR': cache,
            'PYTHONDONTWRITEBYTECODE': '1'}


_ENV_NAMES = frozenset(_clean_env('', '', ''))
# What a worker adds to that by itself: importing this package sets one variable, and bwrap sets PWD when it changes
# directory.
_ORACLE_ENV_NAMES = _ENV_NAMES | {'HDF5_USE_FILE_LOCKING'}
_PINNED_ORACLE_ENV_NAMES = _ENV_NAMES | {'NUMBA_NUM_THREADS'}
_POLICY_ENV_NAMES = _ENV_NAMES | {'PWD'}


# ---------------------------------------------------------------- framed protocol
# The functions down to ``_child_channel`` are also sent, as source text, to the policy process, which must not import
# this module. They may use only ``json``, ``math``, ``os``, ``struct``, ``sys``, ``np`` and one another.
def _require_finite(value):
    """Raise if a NaN or an infinity is anywhere in a JSON-like value. ``json`` alone reads ``1e999`` as infinity."""
    if isinstance(value, (float, np.floating)):
        if not math.isfinite(value):
            raise ValueError('non-finite number')
    elif isinstance(value, dict):
        for key, item in value.items():
            _require_finite(key)
            _require_finite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_finite(item)


def _require_finite_array(array):
    if array.dtype.kind == 'f' and not np.all(np.isfinite(array)):
        raise ValueError('non-finite number')


def _json_scalar(value):
    if isinstance(value, np.generic):
        value = value.item()
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError('non-finite number')
        return value
    raise TypeError('not a JSON value')


def _encode_frame(message, arrays=None):
    """``MICF | json length | raw length | json | raw bytes``; all numbers are finite, arrays are plain numeric."""
    _require_finite(message)
    specs, chunks = [], []
    for name, value in (arrays or {}).items():
        value = np.ascontiguousarray(value)
        if value.dtype.str not in ('<u4', '<f8'):
            raise TypeError('array dtype not allowed')
        _require_finite_array(value)
        specs.append([name, value.dtype.str, list(value.shape)])
        chunks.append(value.tobytes())
    head = json.dumps({'m': message, 'a': specs}, allow_nan=False, default=_json_scalar).encode()
    raw = b''.join(chunks)
    return struct.pack('>4sII', b'MICF', len(head), len(raw)) + head + raw


def _reject_constant(text):
    raise ValueError('non-finite number')


def _decode_frame(read_exact, max_raw=0):
    """Read one frame with ``read_exact(n)``. Sizes are checked before anything is allocated."""
    magic, n_head, n_raw = struct.unpack('>4sII', read_exact(12))
    if magic != b'MICF' or n_head > 1 << 20 or n_raw > max_raw:
        raise ValueError('bad frame')
    envelope = json.loads(read_exact(n_head), parse_constant=_reject_constant)
    _require_finite(envelope)
    raw = read_exact(n_raw) if n_raw else b''
    arrays, offset = {}, 0
    for name, dtype, shape in envelope['a']:
        if dtype not in ('<u4', '<f8') or len(shape) > 2 or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError('bad array')
        count = 1
        for n in shape:
            count *= n
        size = count * np.dtype(dtype).itemsize
        if offset + size > len(raw):
            raise ValueError('bad array')
        array = np.frombuffer(raw, dtype, count, offset).reshape(shape).copy()
        _require_finite_array(array)
        arrays[str(name)] = array
        offset += size
    if offset != len(raw) or not isinstance(envelope['m'], dict):
        raise ValueError('bad frame')
    return envelope['m'], arrays


def _child_channel():
    """Move the pipes off fds 0 and 1 (so a stray ``print`` cannot corrupt a frame); return ``(recv, send)``."""
    inp, out = os.dup(0), os.dup(1)
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    os.close(null)

    def read_exact(n):
        parts = []
        while n:
            part = os.read(inp, min(n, 1 << 20))
            if not part:
                raise EOFError
            parts.append(part)
            n -= len(part)
        return b''.join(parts)

    def send(message, arrays=None):
        view = memoryview(_encode_frame(message, arrays))
        while view:
            view = view[os.write(out, view):]

    return (lambda: _decode_frame(read_exact, 4096 * 4096 * 4)), send


def _attest(home_empty, cache_empty, denied):
    """What a child can see of its own start-up; goes to the evaluator only."""
    pids = sum(name.isdigit() for name in os.listdir('/proc'))
    return {'env_names': sorted(os.environ), 'home_empty': home_empty, 'cache_empty': cache_empty,
            'pid_ns_isolated': os.getpid() <= 2 and pids <= 4,
            'argv': list(sys.orig_argv[1:]), 'isolated': bool(sys.flags.isolated),
            'no_bytecode': bool(sys.dont_write_bytecode),
            'denied_modules': sorted(m for m in sys.modules if m.split('.')[0] in denied)}


def _attested(seen: dict, argv: tuple[str, ...], env_names, sandboxed: bool) -> bool:
    """Whether a worker's report of its own start-up is exactly what the evaluator asked for."""
    return (all(seen.get(key) is True for key in ('home_empty', 'cache_empty', 'isolated', 'no_bytecode'))
            and seen.get('denied_modules') == [] and seen.get('argv') == list(argv[1:])
            and seen.get('env_names') == sorted(env_names)
            and (not sandboxed or (seen.get('pid_ns_isolated') is True and seen.get('denied_findable') == []
                                   and isinstance(seen.get('package_entries'), list)
                                   and all(map(_is_allowed_entry, seen['package_entries'])))))


# ---------------------------------------------------------------- policy sandbox
_SANDBOX_DIRS = ('/sandbox/home', '/sandbox/tmp', '/sandbox/cache')
_NAMESPACES = ('user', 'pid', 'mnt', 'net', 'ipc', 'uts')
# The only third-party packages a policy can import. Adding one needs a review of it and of what it brings along.
POLICY_ALLOWED_PACKAGES = frozenset({'numpy', 'scipy', 'numba', 'llvmlite'})
_PACKAGE_DIRS = tuple(f'{lib}/python*/{kind}-packages' for lib in ('lib', 'lib64', 'local/lib', 'local/lib64')
                      for kind in ('site', 'dist'))


def _find_bwrap() -> str:
    path = '/usr/bin/bwrap' if os.access('/usr/bin/bwrap', os.X_OK) else shutil.which('bwrap')
    if path is None:
        raise ColumnBridgeError('bubblewrap is required to isolate a policy and was not found')
    return path


def _is_allowed_entry(name: Any) -> bool:
    """Whether an entry of a package directory belongs, by its name, to a package in ``POLICY_ALLOWED_PACKAGES``:
    ``pkg``, ``pkg.libs``, ``pkg-<version>.dist-info`` or a compiled module ``pkg<extension suffix>``."""
    if not isinstance(name, str):
        return False
    for suffix in ('.libs', *importlib.machinery.EXTENSION_SUFFIXES):
        if name.endswith(suffix):
            return name[:-len(suffix)] in POLICY_ALLOWED_PACKAGES
    if name.endswith('.dist-info'):
        return name.count('-') == 2 and name.split('-')[0] in POLICY_ALLOWED_PACKAGES
    return name in POLICY_ALLOWED_PACKAGES


def _is_local_install(entry: os.DirEntry) -> bool:
    """An install from a local directory: its metadata records where that is, and its code was never a release."""
    try:
        with open(os.path.join(entry.path, 'direct_url.json'), encoding='utf8') as f:
            return 'dir_info' in json.load(f)
    except FileNotFoundError:
        return False
    except (OSError, ValueError):
        return True


def _package_rules(tree: str, allow: bool) -> dict[str, list[str]]:
    """``{package directory: [entries a policy may see]}`` for every package directory of one installed tree.

    Nothing is allowed if ``allow`` is False. Links are never allowed: they could lead out of the reviewed package.
    """
    found = set()
    for pattern in _PACKAGE_DIRS:
        found.update(map(os.path.realpath, glob.glob(os.path.join(glob.escape(tree), pattern))))
    rules = {}
    for directory in sorted(found):               # real paths: some installations link one version to another
        if not directory.startswith(tree + os.sep):
            continue                              # a link out of the tree; its target is not mounted through it
        with os.scandir(directory) as entries:
            rules[directory] = sorted(
                entry.name for entry in entries if allow and _is_allowed_entry(entry.name) and not entry.is_symlink()
                and entry.is_file() == entry.name.endswith(tuple(importlib.machinery.EXTENSION_SUFFIXES))
                and not (entry.name.endswith('.dist-info') and _is_local_install(entry)))
    return rules


def _system_libraries() -> list[str]:
    """The per-machine shared-library directories, the only parts of ``/usr`` that are mounted.

    Applications keep private Python packages all over ``/usr``, so there is no fallback to it or to ``/usr/lib``.
    """
    libraries = [*sorted(glob.glob('/usr/lib/*-linux-*')), '/usr/lib32', '/usr/lib64', '/usr/libx32']
    libraries = [path for path in libraries if os.path.isdir(path) and not os.path.islink(path)]
    if not libraries:
        raise ColumnBridgeError('unsupported system library layout for policy sandbox')
    return libraries


def _sandbox_args(home: str, tmp: str, cache: str) -> list[str]:
    """``bwrap`` options for the policy. Everything that is not named here does not exist in the sandbox."""
    args = ['--unshare-all', '--unshare-user', '--die-with-parent', '--new-session', '--cap-drop', 'ALL',
            '--hostname', 'sandbox', '--clearenv']
    venv, base = os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)
    if (base + os.sep).startswith('/usr/'):
        raise ColumnBridgeError('policy sandbox requires a non-/usr Python base prefix')
    in_venv = venv != base
    installed = _system_libraries()               # trees the harness must not be in, outside their package directories
    for tree in installed:
        args += ['--ro-bind', tree, tree]
    for path in ('/bin', '/sbin', '/lib', '/lib32', '/lib64', '/libx32'):
        if os.path.islink(path):                  # merged /usr; on a split system these are real directories
            args += ['--symlink', os.readlink(path), path]
        elif os.path.isdir(path):
            args += ['--ro-bind', path, path]
    for path in ('/etc/ld.so.cache', '/etc/alternatives'):
        args += ['--ro-bind-try', path, path]
    args += ['--proc', '/proc', '--dev', '/dev']

    # Interpreter: only bin and lib of the base installation. From a virtual environment: only its interpreter links
    # and pyvenv.cfg. Package directories start empty; the reviewed packages are then bound back in one by one.
    spellings = ((base, sys.base_prefix), (venv, sys.prefix))

    def spelled(path: str) -> list[str]:
        return sorted({path} | {name + path[len(real):] for real, name in spellings if path.startswith(real + os.sep)})

    rules = {directory: names for directory, names in _package_rules('/usr', allow=False).items()
             if any(directory.startswith(tree + os.sep) for tree in installed)}
    for source in (os.path.join(base, 'bin'), os.path.join(base, 'lib')):
        if os.path.isdir(source):
            installed.append(source)
            for target in spelled(source):
                args += ['--ro-bind', source, target]
    rules |= _package_rules(base, allow=not in_venv)
    if in_venv:
        installed.append(venv)
        rules |= _package_rules(venv, allow=True)
        if not venv.startswith('/usr/'):
            for target in spelled(os.path.join(venv, 'pyvenv.cfg')):
                args += ['--ro-bind', os.path.join(venv, 'pyvenv.cfg'), target]
            with os.scandir(os.path.join(venv, 'bin')) as entries:
                for entry in sorted(entries, key=lambda e: e.name):
                    if re.fullmatch(r'python[\d.]*', entry.name):
                        for target in spelled(entry.path):
                            args += (['--symlink', os.readlink(entry.path), target] if entry.is_symlink()
                                     else ['--ro-bind', entry.path, target])
    for directory, allowed in rules.items():
        for target in spelled(directory):
            args += ['--tmpfs', target]
            for name in allowed:
                args += ['--ro-bind', os.path.join(directory, name), os.path.join(target, name)]
            args += ['--remount-ro', target]
    package = os.path.dirname(os.path.realpath(__file__))
    package_home = next((d for d in rules if package.startswith(d + os.sep)), None)
    if package_home is not None:
        exposed = package[len(package_home) + 1:].split(os.sep)[0] in rules[package_home]
    else:
        exposed = any(package.startswith(tree + os.sep) for tree in installed)
    if exposed:
        raise ColumnBridgeError('the harness would be visible inside the policy sandbox')

    for source, target in zip((home, tmp, cache), _SANDBOX_DIRS):
        args += ['--bind', source, target]
    for name, value in _clean_env(*_SANDBOX_DIRS).items():
        args += ['--setenv', name, value]
    return args + ['--remount-ro', '/', '--chdir', _SANDBOX_DIRS[0]]


def _proc_status(proc_dir: int) -> str:
    """``status`` of the process whose ``/proc`` directory is open as ``proc_dir``; empty once it has ended.

    An open directory keeps naming the same process, so a recycled PID cannot be mistaken for it.
    """
    try:
        fd = os.open('status', os.O_RDONLY, dir_fd=proc_dir)
        try:
            text = os.read(fd, 1 << 16).decode(errors='replace')
        finally:
            os.close(fd)
    except (FileNotFoundError, ProcessLookupError):
        return ''
    return '' if '\nState:\tZ' in text or '\nState:\tX' in text else text


def _sandbox_init(info_fd: int, parent: int, timeout_s: float = 30.0) -> tuple[int, int]:
    """``(pid, open /proc directory)`` of the sandbox's first process, after checking from outside that it is the
    child of ``parent`` and in namespaces of its own."""
    end, text = time.monotonic() + timeout_s, b''
    poller = select.poll()
    poller.register(info_fd, select.POLLIN)
    while b'}' not in text:
        if not poller.poll(max(0.0, end - time.monotonic()) * 1000):
            raise TimeoutError
        part = os.read(info_fd, 4096)
        if not part:
            raise EOFError
        text += part
    pid = json.loads(text)['child-pid']
    proc_dir = os.open(f'/proc/{pid}', os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in _NAMESPACES:
            if os.readlink(f'ns/{name}', dir_fd=proc_dir) == os.readlink(f'/proc/self/ns/{name}'):
                raise ValueError('namespace is shared')
        if f'\nPPid:\t{parent}\n' not in _proc_status(proc_dir):
            raise ValueError('not the process that was started')
    except BaseException:
        os.close(proc_dir)
        raise
    return pid, proc_dir


def _kill_sandbox(pid: int, proc_dir: int, timeout_s: float = 30.0) -> bool:
    """Kill the first process of the sandbox's PID namespace and wait until it has ended.

    The kernel then kills every other process of that namespace, and lets the first one end only when all the others
    are gone. So this also covers grandchildren that left the session or process group.
    """
    end = time.monotonic() + timeout_s
    try:
        if _proc_status(proc_dir):
            os.kill(pid, signal.SIGKILL)
        while _proc_status(proc_dir):
            if time.monotonic() > end:
                return False
            time.sleep(0.002)
        return True
    except ProcessLookupError:
        return True
    finally:
        os.close(proc_dir)


def _start_sandboxed(argv: tuple[str, ...], home: str, tmp: str, cache: str) -> tuple[subprocess.Popen, tuple]:
    """Start ``argv`` under ``bwrap``. The options travel on a descriptor, so no host path is on a command line."""
    bwrap, options = _find_bwrap(), _sandbox_args(home, tmp, cache)
    info_r, info_w = os.pipe()
    proc, args_file = None, None
    try:
        args_file = tempfile.TemporaryFile(dir=_scratch_root())        # unlinked at once: it has no name to find
        args_file.write(b''.join(os.fsencode(a) + b'\0' for a in [*options, '--info-fd', str(info_w)]))
        args_file.seek(0)
        args_fd = args_file.fileno()
        proc = subprocess.Popen(
            [bwrap, '--args', str(args_fd), '--', *argv], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL, bufsize=0, env=_clean_env(*_SANDBOX_DIRS), cwd='/', close_fds=True,
            start_new_session=True, pass_fds=(args_fd, info_w))
        os.close(info_w)
        info_w = -1
        return proc, _sandbox_init(info_r, proc.pid)
    except Exception:
        if proc is not None:
            _reap(proc, (), None, {})             # --die-with-parent ends the sandbox with it
        raise ColumnBridgeError('policy sandbox could not be started') from None
    finally:
        if args_file is not None:
            args_file.close()
        for fd in (info_r, info_w):
            if fd >= 0:
                os.close(fd)


def _reap(proc, directories, sandbox_init, outcome) -> None:
    """Kill, wait, close, delete. ``outcome['gone']`` is True only if nothing that a sandbox ran is left."""
    gone = _kill_sandbox(*sandbox_init) if sandbox_init is not None else True
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    for pipe in (proc.stdin, proc.stdout):
        try:
            pipe.close()
        except OSError:
            pass
    proc.wait()
    for directory in directories:
        _remove_tree(directory)
    outcome['gone'] = gone


class _FramedChild:
    """One fresh interpreter in a clean environment, reachable only through two framed pipes.

    With ``sandbox`` it also runs in its own namespaces (see the module docstring). ``pid`` is then that of ``bwrap``.
    """

    def __init__(self, argv: tuple[str, ...], cache: ColdNumbaCache, sandbox: bool = False, *,
                 extra_env: dict[str, str] | None = None) -> None:
        self.cache, root = cache, _scratch_root()
        if extra_env and sandbox:
            raise ColumnBridgeError('extra_env is not permitted in the policy sandbox')
        directories = [str(cache.claim())]
        sandbox_init = None
        try:
            for kind in ('home_', 'tmp_'):
                directories.append(tempfile.mkdtemp(prefix=_PREFIX + kind, dir=root))
            cache_path, home, tmp = directories
            if sandbox:
                self._proc, sandbox_init = _start_sandboxed(argv, home, tmp, cache_path)
            else:
                env = _clean_env(home, tmp, cache_path)
                if extra_env:
                    if set(extra_env) & _ENV_NAMES:
                        raise ColumnBridgeError('extra_env cannot override base worker environment')
                    env.update(extra_env)
                self._proc = subprocess.Popen(
                    list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0,
                    env=env, cwd=home, close_fds=True, start_new_session=True)
        except (OSError, ColumnBridgeError) as exc:
            for directory in directories:
                _remove_tree(directory)
            message = str(exc) if isinstance(exc, ColumnBridgeError) else 'isolated worker could not be started'
            raise ColumnBridgeError(message) from None
        self.directories = tuple(directories)
        os.set_blocking(self._proc.stdin.fileno(), False)
        os.set_blocking(self._proc.stdout.fileno(), False)
        self._outcome: dict[str, bool] = {}
        self._finalizer = weakref.finalize(self, _reap, self._proc, directories, sandbox_init, self._outcome)

    @property
    def pid(self) -> int:
        return self._proc.pid

    @property
    def revoked(self) -> bool:
        """The process is gone and both pipe ends are closed. In a sandbox: so is everything it ever started."""
        return (not self._finalizer.alive and self._outcome.get('gone') is True
                and self._proc.returncode is not None and self._proc.stdin.closed)

    def revoke(self, grace_s: float = 0.0) -> None:
        """End the process and its group (in a sandbox: its whole PID namespace), close the pipes, delete its
        directories. Returns when that is done. Idempotent."""
        if self._finalizer.alive and grace_s:
            end = time.monotonic() + grace_s       # WNOWAIT keeps the group ID reserved until _reap has used it
            while (os.waitid(os.P_PID, self._proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
                   and time.monotonic() < end):
                time.sleep(0.005)
        self._finalizer()

    @staticmethod
    def _wait(fd: int, event: int, deadline: float) -> None:
        poller = select.poll()
        poller.register(fd, event)
        if not poller.poll(max(0.0, deadline - time.monotonic()) * 1000):
            raise TimeoutError

    def send_bytes(self, data: bytes, timeout_s: float) -> None:
        if self.revoked:
            raise ColumnEpisodeClosed('worker pipes are revoked')
        deadline, view, fd = time.monotonic() + timeout_s, memoryview(data), self._proc.stdin.fileno()
        while view:
            self._wait(fd, select.POLLOUT, deadline)
            try:
                view = view[os.write(fd, view):]
            except BlockingIOError:
                continue

    def recv(self, timeout_s: float, max_raw: int = 0) -> tuple[dict, dict[str, np.ndarray]]:
        if self.revoked:
            raise ColumnEpisodeClosed('worker pipes are revoked')
        deadline, fd = time.monotonic() + timeout_s, self._proc.stdout.fileno()

        def read_exact(n: int) -> bytes:
            parts = []
            while n:
                self._wait(fd, select.POLLIN, deadline)
                try:
                    part = os.read(fd, min(n, 1 << 20))
                except BlockingIOError:
                    continue
                if not part:
                    raise EOFError
                parts.append(part)
                n -= len(part)
            return b''.join(parts)

        return _decode_frame(read_exact, max_raw)


def _public_commands(lens: dict[str, float], direction: dict[str, int], deflector: dict[str, list[float] | tuple[float, float]],
                     specimen: bool, ht_offset: float) -> dict[str, Any]:
    return {'lens_excitation': dict(lens), 'lens_direction': dict(direction),
            'deflector': {k: list(v) for k, v in deflector.items()}, 'specimen_inserted': specimen,
            'ht_offset_V': ht_offset}


# ---------------------------------------------------------------- public command ledger
@dataclass
class _Commands:
    """Everything the policy has commanded. The public state is built from this and never from the oracle."""
    lens: dict[str, float] = field(default_factory=lambda: dict.fromkeys(LENSES, 1.0))
    direction: dict[str, int] = field(default_factory=lambda: dict.fromkeys(LENSES, 1))
    deflector: dict[str, list[float]] = field(default_factory=lambda: {n: [0.0, 0.0] for n in DEFLECTORS})
    specimen: bool = True
    ht_offset: float = 0.0

    def _excite(self, name: str, value: float) -> None:
        if value != self.lens[name]:              # an unchanged excitation keeps the hysteresis direction
            self.direction[name] = 1 if value > self.lens[name] else -1
        self.lens[name] = value

    def after(self, action: str, p: dict[str, Any]) -> '_Commands':
        new = deepcopy(self)
        if action == 'set_lens':
            new._excite(p['name'], p['excitation'])
        elif action == 'set_deflector':
            new.deflector[p['name']] = [p['x'], p['y']]
        elif action == 'set_specimen':
            new.specimen = p['inserted']
        elif action == 'set_ht_offset':
            new.ht_offset = p['volts']
        elif action == 'reset_commands':
            for name in LENSES:
                new._excite(name, 1.0)
            new.deflector, new.specimen, new.ht_offset = {n: [0.0, 0.0] for n in DEFLECTORS}, True, 0.0
        else:
            raise ActionError('unknown action')
        return new

    def public(self) -> dict[str, Any]:
        return _public_commands(self.lens, self.direction, self.deflector, self.specimen, self.ht_offset)


# ---------------------------------------------------------------- synthetic oracle (runs in the worker only)
class FakeSentinelColumnOracle:
    """Synthetic stand-in with the pinned oracle's method names. It is **not** a column model.

    Its truth and images come from a hash domain of their own, so a sentinel seed says nothing about the real column
    with the same number. Seeds and a canary are planted wherever a careless adapter would forward them.
    """

    def __init__(self, level: str, seed: int, faults=()) -> None:
        self.level, self.seed, self.faults = level, seed, frozenset(faults)
        self.canary = self.planted_canary(level, seed)
        self._maybe_raise('raise_on_start')
        rng = np.random.default_rng(self._digest(level, seed, 'truth'))
        self._truth = {el: {p: self._draw(rng, el, p) for p in params}
                       for el, params in HIDDEN_PARAMETERS[level].items()}
        self.lens, self.lens_dir = dict.fromkeys(LENSES, 1.0), dict.fromkeys(LENSES, 1)
        self.deflector = {n: (0.0, 0.0) for n in DEFLECTORS}
        self.specimen_in, self.ht_offset_V, self.acquisitions = True, 0.0, 0

    @staticmethod
    def _digest(*parts) -> int:
        return int(hashlib.sha256('|'.join(map(str, ('fake-sentinel', *parts))).encode()).hexdigest()[:16], 16)

    @classmethod
    def planted_canary(cls, level: str, seed: int) -> str:
        return f'SENTINEL_CANARY_{cls._digest(level, seed, "canary"):x}'

    @staticmethod
    def _draw(rng, element: str, param: str) -> float:
        if param == 'hysteresis':
            return float(rng.uniform(0.0005, 0.005))
        nominal = NOMINAL_GEOMETRY[element]
        return nominal[param] + prior_scale(param, nominal) * float(np.clip(rng.normal(), -2.5, 2.5))

    def _maybe_raise(self, fault: str) -> None:
        if fault in self.faults:
            raise RuntimeError(f'{self.canary} SECRET_CANARY /private/path seed={self.seed}')

    # public calls of the real oracle, each with planted extras
    def nominal(self) -> dict:
        out = deepcopy(NOMINAL_GEOMETRY)
        for name in out:
            out[name].update(as_built={'seed': self.seed, 'truth': self._truth.get(name)}, note=self.canary)
        out['_config'] = {'nested': {'seed': self.seed, 'canary': self.canary}}
        return out

    def state(self) -> dict:
        return {'level': self.level, 'seed': self.seed, 'lens': dict(self.lens), 'acquisitions': self.acquisitions,
                'diagnostics': {'config': {'seed': self.seed}, 'canary': self.canary, 'truth': self._truth}}

    def set_lens(self, name, excitation):
        if excitation != self.lens[name]:
            self.lens_dir[name] = 1 if excitation > self.lens[name] else -1
        self.lens[name] = float(excitation)
        if 'direction_drift' in self.faults:
            self.lens_dir[name] *= -1

    def set_deflector(self, name, x, y):
        self.deflector[name] = (float(x), float(y))

    def set_specimen(self, inserted):
        self.specimen_in = bool(inserted)
        if 'ghost_frame_on_command' in self.faults:
            self.acquisitions += 1                # a frame nobody logged

    def set_ht_offset(self, volts):
        self._maybe_raise('raise_on_command')
        self.ht_offset_V = float(volts)

    def reset(self):
        for name in LENSES:
            if self.lens[name] != 1.0:
                self.lens_dir[name] = 1 if self.lens[name] < 1.0 else -1
            self.lens[name] = 1.0
        self.deflector = {n: (0.0, 0.0) for n in DEFLECTORS}
        self.specimen_in, self.ht_offset_V = True, 0.0

    def acquire(self, exposure_s: float = 0.01, binning: int = 8) -> dict:
        """A seeded Gaussian spot whose place and size depend on the hidden values and commands."""
        self._maybe_raise('raise_on_acquire')
        if 'hang_on_acquire' in self.faults:
            time.sleep(3600)
        rng = np.random.default_rng(self._digest(self.level, self.seed, 'frame', self.acquisitions))
        radius, shift = 4.0 * (1 + 1e-4 * self.ht_offset_V), np.zeros(2)
        for name in LENSES:
            hidden = self._truth.get(name, {})
            radius *= 1 + 0.2 * (self.lens[name] * hidden.get('gain', 1.0)
                                 * (1 + hidden.get('hysteresis', 0.0) * self.lens_dir[name]) - 1)
        for name in DEFLECTORS:
            nominal = {**NOMINAL_GEOMETRY[name], **self._truth.get(name, {})}
            c, s = math.cos(math.radians(nominal['rotation_deg'])), math.sin(math.radians(nominal['rotation_deg']))
            x, y = self.deflector[name]
            shift += 40.0 * nominal['gain_mT_per_unit'] * np.array([x * c - y * s, x * s + y * c])
        current = 1e-9
        electrons = current * exposure_s / 1.602176634e-19
        n = int(min(max(electrons, 1), 50_000))
        xy = rng.normal(0.0, radius, (n, 2)) + shift                                          # mm
        if self.specimen_in:
            xy = xy[rng.random(n) > 0.5]
        npx, px = CAMERA_PX // binning, 0.014 * binning
        ix, iy = np.floor(xy[:, 0] / px + npx / 2).astype(int), np.floor(npx / 2 - xy[:, 1] / px).astype(int)
        on = (ix >= 0) & (ix < npx) & (iy >= 0) & (iy < npx)
        image = np.zeros((npx, npx), np.uint32)
        cells, hits = np.unique(iy[on] * npx + ix[on], return_counts=True)
        image.flat[cells] = rng.poisson(hits * electrons / n)
        self.acquisitions += 2 if 'ghost_frame_on_acquire' in self.faults else 1
        if 'malformed_image' in self.faults:
            image = image[:-1]
        return {'image': image, 'pixel_size_m': px * 1e-3, 'binning': binning, 'exposure_s': exposure_s,
                'electrons': electrons, 'beam_current_A': current, 'seed': self.seed, 'note': self.canary,
                'diagnostics': {'spot_mm': radius, 'seed': self.seed}}

    def truth(self) -> dict:
        return deepcopy(self._truth)


# ---------------------------------------------------------------- oracle worker
_FRAME_FIELDS = ('pixel_size_m', 'binning', 'exposure_s', 'electrons', 'beam_current_A')


def _oracle_commands(oracle) -> dict[str, Any]:
    """The oracle's own copy of the commands, for comparison with the evaluator's ledger."""
    return _public_commands(oracle.lens, oracle.lens_dir, oracle.deflector, oracle.specimen_in, oracle.ht_offset_V)


def _oracle_call(oracle, op: str, p: dict[str, Any]) -> None:
    """The only oracle commands that can be reached. There is no generic forwarding."""
    if op == 'set_lens':
        oracle.set_lens(p['name'], p['excitation'])
    elif op == 'set_deflector':
        oracle.set_deflector(p['name'], p['x'], p['y'])
    elif op == 'set_specimen':
        oracle.set_specimen(p['inserted'])
    elif op == 'set_ht_offset':
        oracle.set_ht_offset(p['volts'])
    elif op == 'reset_commands':
        oracle.reset()
    else:
        raise ValueError('operation not allowed')


def _gate_worker_init(init: dict[str, Any]) -> None:
    """The seed rules again, inside the worker: whoever starts it directly gets no further than through a manifest."""
    _refuse_salt()
    if 'seed' not in init:
        raise ColumnManifestError('column ID is missing')
    _deny_seed(init['seed'])
    if init.get('level') not in LEVELS:
        raise ColumnManifestError('unknown level')
    if init.get('backend') != SENTINEL_BACKEND:
        blocks = PRACTICE_BLOCKS[init['level']]
        if init.get('split') not in blocks or init['seed'] not in blocks[init['split']]:
            raise ColumnManifestError('column ID is outside its practice reservation')
    if init.get('backend') not in ENABLED_BACKENDS:
        raise ColumnManifestError('backend not enabled')


def _oracle_worker_main() -> int:
    """Serve one column on stdin/stdout, then exit. Failures are reported as fixed codes, never as text."""
    cold = os.listdir(os.environ['NUMBA_CACHE_DIR']) == [] and 'numba' not in sys.modules
    home_empty = os.listdir(os.environ['HOME']) == []
    recv, send = _child_channel()
    try:
        init, _ = recv()
        if not (cold and home_empty):
            send({'ok': False, 'code': 'not_cold'})
            return 1
        started = time.perf_counter()
        try:
            _gate_worker_init(init)
            oracle = FakeSentinelColumnOracle(init['level'], init['seed'], init['faults'])
            reply = {'ok': True, 'nominal': _public_nominal(oracle.nominal()), 'commands': _oracle_commands(oracle),
                     'acquisitions': oracle.acquisitions, 'attestation': _attest(home_empty, cold, ())}
        except Exception:
            send({'ok': False, 'code': 'start_failed'})
            return 1
        compile_s, acquire_s = time.perf_counter() - started, 0.0
        send(reply)
        while True:
            request, _ = recv()
            op = request.get('op')
            try:
                if op == 'close':
                    send({'ok': True, 'truth': oracle.truth(), 'acquisitions': oracle.acquisitions,
                          'timings': {'compile_s': compile_s, 'acquire_s': acquire_s, 'cpu_s': time.process_time()}})
                    return 0
                if op == 'acquire':
                    if request['commands'] != _oracle_commands(oracle):
                        send({'ok': False, 'code': 'desync'})
                        continue
                    t0 = time.perf_counter()
                    raw = oracle.acquire(exposure_s=request['exposure_s'], binning=request['binning'])
                    acquire_s += time.perf_counter() - t0
                    send({'ok': True, 'frame': {k: raw[k] for k in _FRAME_FIELDS},
                          'acquisitions': oracle.acquisitions}, {'image': raw['image'].astype('<u4')})
                else:
                    _oracle_call(oracle, op, request['params'])
                    send({'ok': True, 'commands': _oracle_commands(oracle), 'acquisitions': oracle.acquisitions})
            except OSError:
                raise
            except Exception:
                send({'ok': False, 'code': 'oracle_error'})
    except Exception:                            # the evaluator is gone, or what arrived is not a frame
        for name in ('NUMBA_CACHE_DIR', 'TMPDIR', 'HOME'):
            if os.path.basename(os.environ[name]).startswith(_PREFIX):     # only directories this module made
                shutil.rmtree(os.environ[name], ignore_errors=True)
        return 1


def _gate_pinned_worker_init(init: dict[str, Any]) -> None:
    """Inside the isolated pinned-oracle worker: verify seed, practice block, no mic_agent, and pinned file digests."""
    _refuse_salt()
    if init.get('backend') != PRACTICE_BACKEND:
        raise ValueError('wrong backend')
    if 'seed' not in init:
        raise ValueError('column ID is missing')
    _deny_seed(init['seed'])
    level = init.get('level')
    if level not in LEVELS:
        raise ValueError('unknown level')
    blocks = PRACTICE_BLOCKS[level]
    if init.get('split') not in blocks or init['seed'] not in blocks[init['split']]:
        raise ValueError('column ID is outside its practice reservation')
    if 'mic_agent' in sys.modules or importlib.util.find_spec('mic_agent') is not None:
        raise ValueError('oracle environment must not expose mic_agent')
    edmore_root = init.get('edmore_root')
    if not isinstance(edmore_root, str) or not edmore_root:
        raise ValueError('edmore_root is missing')
    _verify_pinned_files(Path(edmore_root), PINNED_EDMORE_FILES)


def _pinned_oracle_worker_main() -> int:
    """Serve one pinned-EDMORE practice column in the isolated oracle venv, then exit."""
    recv, send = _child_channel()
    try:
        send({'op': 'ready'})
        init, _ = recv()
        if not (CACHE_EMPTY and HOME_EMPTY):
            send({'ok': False, 'code': 'not_cold'})
            return 1
        started = time.perf_counter()
        try:
            _gate_pinned_worker_init(init)
            edmore_real = os.path.realpath(init['edmore_root'])
            talos_root = os.path.join(edmore_real, 'vendor', 'talos-twin')
            if talos_root not in sys.path:
                sys.path.insert(0, talos_root)
            mod = importlib.import_module('tem_twin3.column_oracle.oracle')
            oracle = mod.ColumnOracle(level=init['level'], seed=init['seed'], verbose=False)
            attestation = {
                **_attest(HOME_EMPTY, CACHE_EMPTY, ('mic_agent',)),
                'denied_findable': sorted(n for n in ('mic_agent',) if importlib.util.find_spec(n) is not None),
            }
            reply = {'ok': True, 'nominal': _public_nominal(oracle.nominal()), 'commands': _oracle_commands(oracle),
                     'acquisitions': oracle.acquisitions, 'attestation': attestation}
        except Exception:
            send({'ok': False, 'code': 'start_failed'})
            return 1
        compile_s, acquire_s = time.perf_counter() - started, 0.0
        send(reply)
        while True:
            request, _ = recv()
            op = request.get('op')
            try:
                if op == 'close':
                    send({'ok': True, 'truth': oracle.truth(), 'acquisitions': oracle.acquisitions,
                          'timings': {'compile_s': compile_s, 'acquire_s': acquire_s, 'cpu_s': time.process_time()}})
                    return 0
                if op == 'acquire':
                    if request['commands'] != _oracle_commands(oracle):
                        send({'ok': False, 'code': 'desync'})
                        continue
                    t0 = time.perf_counter()
                    raw = oracle.acquire(exposure_s=request['exposure_s'], binning=request['binning'])
                    acquire_s += time.perf_counter() - t0
                    send({'ok': True, 'frame': {k: raw[k] for k in _FRAME_FIELDS},
                          'acquisitions': oracle.acquisitions}, {'image': raw['image'].astype('<u4')})
                else:
                    _oracle_call(oracle, op, request['params'])
                    send({'ok': True, 'commands': _oracle_commands(oracle), 'acquisitions': oracle.acquisitions})
            except OSError:
                raise
            except Exception:
                send({'ok': False, 'code': 'oracle_error'})
    except Exception:
        for name in ('NUMBA_CACHE_DIR', 'TMPDIR', 'HOME'):
            if os.path.basename(os.environ[name]).startswith(_PREFIX):
                shutil.rmtree(os.environ[name], ignore_errors=True)
        return 1


def _pinned_oracle_bootstrap() -> bytes:
    """Self-contained source of the isolated pinned-oracle worker: never imports ``mic_agent``."""
    parts = [
        'from __future__ import annotations',
        'import os, sys',
        "HOME_EMPTY = os.listdir(os.environ['HOME']) == []",
        "CACHE_EMPTY = os.listdir(os.environ['NUMBA_CACHE_DIR']) == [] and 'numba' not in sys.modules",
        'import hashlib, hmac, importlib, importlib.util, json, math, re, shutil, struct, time',
        'from pathlib import Path',
        'from typing import Any',
        'import numpy as np',
        'class ColumnManifestError(ValueError):\n    pass',
        f'LENSES = {LENSES!r}',
        f'DEFLECTORS = {DEFLECTORS!r}',
        f'LEVELS = {LEVELS!r}',
        f'NOMINAL_GEOMETRY = {NOMINAL_GEOMETRY!r}',
        f'BURNED_SEEDS = range({BURNED_SEEDS.start}, {BURNED_SEEDS.stop})',
        f'QUARANTINED_SEEDS = range({QUARANTINED_SEEDS.start}, {QUARANTINED_SEEDS.stop})',
        f'PROTECTED_FROM = {PROTECTED_FROM!r}',
        f'PRACTICE_BLOCKS = {PRACTICE_BLOCKS!r}',
        f'PRACTICE_BACKEND = {PRACTICE_BACKEND!r}',
        f'_PREFIX = {_PREFIX!r}',
        f'_FRAME_FIELDS = {_FRAME_FIELDS!r}',
        f'PINNED_EDMORE_FILES = {dict(PINNED_EDMORE_FILES)!r}',
    ]
    parts += [inspect.getsource(o) for o in (
        _refuse_salt, _deny_seed, _verify_pinned_files, _require_finite, _require_finite_array, _json_scalar,
        _encode_frame, _reject_constant, _decode_frame, _child_channel, _attest, _public_commands, _oracle_commands,
        _oracle_call, _public_nominal, _gate_pinned_worker_init, _pinned_oracle_worker_main)]
    source = '\n'.join(parts + ['raise SystemExit(_pinned_oracle_worker_main())']).encode()
    return len(source).to_bytes(4, 'big') + source


def _public_nominal(raw: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Copy the known public design numbers out of ``raw`` by name; anything else is dropped."""
    return {element: {key: float(raw[element][key]) for key in keys} for element, keys in NOMINAL_GEOMETRY.items()}


def _verify_nominal_geometry(raw: Any) -> None:
    """Refuse a worker whose "design" numbers differ from the public table: they could be as-built values."""
    if not isinstance(raw, dict) or set(raw) != set(NOMINAL_GEOMETRY):
        raise ColumnBridgeError('oracle worker reported an unexpected nominal geometry')
    for element, expected in NOMINAL_GEOMETRY.items():
        if not isinstance(raw[element], dict) or set(raw[element]) != set(expected):
            raise ColumnBridgeError('oracle worker reported an unexpected nominal geometry')
        for key, value in raw[element].items():
            if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                    or not math.isclose(value, expected[key], rel_tol=0.0, abs_tol=1e-12)):
                raise ColumnBridgeError('oracle worker reported an unexpected nominal geometry')


ORACLE_WORKER_ARGV = (sys.executable, '-I', '-B', '-m', 'mic_agent.column_instrument', '--oracle-worker')


class SubprocessOracleBridge:
    """Evaluator-side handle on the oracle worker. Holds no truth until :meth:`close` has ended the worker."""

    argv = ORACLE_WORKER_ARGV

    def __init__(self, manifest: ColumnSplitManifest, seed: int, *, cache: ColdNumbaCache | None = None,
                 timeout_s: float = 600.0, practice_config: PinnedOracleConfig | None = None) -> None:
        seed = validate_column_seed(seed, manifest)
        if manifest.backend == SENTINEL_BACKEND:
            if practice_config is not None:
                raise ColumnBridgeError('practice_config is only valid with the pinned_oracle backend')
            if manifest.backend not in ENABLED_BACKENDS:
                raise ColumnBridgeError('this oracle backend is not enabled; only the synthetic sentinel may run')
            worker_argv, expected_env = self.argv, _ORACLE_ENV_NAMES
            extra_env, edmore_real = None, None
        elif manifest.backend == PRACTICE_BACKEND:
            if practice_config is None:
                raise ColumnBridgeError('this oracle backend is not enabled; provide a verified PinnedOracleConfig to run pinned_oracle')
            py_abs, edmore_real = validate_pinned_oracle_config(practice_config)
            worker_argv = (py_abs, '-I', '-B', '-c', PINNED_ORACLE_LOADER)
            expected_env = _PINNED_ORACLE_ENV_NAMES
            extra_env = {'NUMBA_NUM_THREADS': str(practice_config.numba_num_threads)}
        else:
            raise ColumnBridgeError('this oracle backend is not enabled; only the synthetic sentinel may run')
        self.timeout_s = timeout_s
        owns_cache = cache is None
        self.cache = cache if cache is not None else allocate_cold_numba_cache()
        try:
            self.cache.require_tmpfs()
            if extra_env is None:
                self._child = _FramedChild(worker_argv, self.cache)
            else:
                self._child = _FramedChild(worker_argv, self.cache, extra_env=extra_env)
        except Exception:
            if owns_cache:
                self.cache.cleanup()
            raise
        try:
            if manifest.backend == PRACTICE_BACKEND:
                self._child.send_bytes(_pinned_oracle_bootstrap(), min(60.0, self.timeout_s))
                ready, _ = self._child.recv(min(60.0, self.timeout_s))
                if ready != {'op': 'ready'}:
                    raise ColumnBridgeError('oracle worker failed to start')
                init_msg = {'backend': manifest.backend, 'level': manifest.level, 'split': manifest.split,
                            'seed': seed, 'edmore_root': edmore_real}
            else:
                init_msg = {'backend': manifest.backend, 'level': manifest.level, 'split': manifest.split,
                            'seed': seed, 'faults': list(manifest.sentinel_faults)}
            reply, _ = self._request(init_msg)
            _verify_nominal_geometry(reply['nominal'])
            self.attestation = reply['attestation']
            if not _attested(self.attestation, worker_argv, expected_env, sandboxed=False):
                raise ColumnBridgeError('oracle worker did not start clean')
            if manifest.backend == PRACTICE_BACKEND and self.attestation.get('denied_findable') != []:
                raise ColumnBridgeError('oracle worker did not start clean')
            self.cache.cold_start_verified = True
            fresh = reply['acquisitions'] == 0 and reply['commands'] == _Commands().public()
        except Exception:
            self.terminate()
            raise ColumnBridgeError('oracle worker failed to start') from None
        if not fresh:
            self.terminate()
            raise ColumnBridgeError('oracle worker did not start in the nominal state')

    @property
    def pid(self) -> int:
        return self._child.pid

    @property
    def closed(self) -> bool:
        return self._child.revoked

    def _request(self, message: dict, max_raw: int = 0) -> tuple[dict, dict[str, np.ndarray]]:
        """One round trip. ``ColumnOracleError`` = the worker answered with a failure code; ``ColumnBridgeError`` =
        no trustworthy answer at all."""
        if self.closed:
            raise ColumnEpisodeClosed('oracle bridge is closed')
        try:
            self._child.send_bytes(_encode_frame(message), self.timeout_s)
            reply, arrays = self._child.recv(self.timeout_s, max_raw)
        except Exception:
            self.terminate()
            raise ColumnBridgeError('oracle worker stopped answering') from None
        if reply.get('ok') is not True:
            raise ColumnOracleError('oracle worker refused the request')
        return reply, arrays

    def command(self, action: str, params: dict[str, Any]) -> dict:
        return self._request({'op': action, 'params': params})[0]

    def acquire(self, exposure_s: float, binning: int, commands: dict[str, Any]) -> tuple[dict, np.ndarray]:
        reply, arrays = self._request({'op': 'acquire', 'exposure_s': exposure_s, 'binning': binning,
                                       'commands': commands}, (CAMERA_PX // binning) ** 2 * 4)
        return reply, arrays['image']

    def close(self) -> dict:
        """Ask for the final frame (truth, count, timings), end the worker and revoke its pipes."""
        try:
            return self._request({'op': 'close'})[0]
        finally:
            self._child.revoke(grace_s=5.0)

    def terminate(self) -> None:
        self._child.revoke()


# ---------------------------------------------------------------- action vocabulary
def _schema(**properties) -> dict[str, Any]:
    required = [k for k, v in properties.items() if 'default' not in v]
    return {'type': 'object', 'properties': properties, 'required': required, 'additionalProperties': False}


def _number(bounds, **extra) -> dict[str, Any]:
    return {'type': 'number', 'minimum': bounds[0], 'maximum': bounds[1], **extra}


_ACTIONS = (
    ActionSpec('set_lens', 'Set one lens excitation relative to its nominal design value.',
               _schema(name={'type': 'string', 'enum': list(LENSES)}, excitation=_number(LENS_RANGE)),
               'Peak field scales with excitation. With hysteresis, the direction of the last change matters.'),
    ActionSpec('set_deflector', 'Set one deflector, in command units (nominally 0.1 mT each).',
               _schema(name={'type': 'string', 'enum': list(DEFLECTORS)}, x=_number(DEFLECTOR_RANGE),
                       y=_number(DEFLECTOR_RANGE)),
               'The kick is turned by the coil rotation and grows with the distance to the camera.'),
    ActionSpec('set_specimen', 'Insert or retract the calibration specimen.', _schema(inserted={'type': 'boolean'}),
               'A cross grating on a gold crystal film adds shadows and diffracted beams.'),
    ActionSpec('set_ht_offset', 'Offset the high tension, in volts.', _schema(volts=_number(HT_RANGE_V)),
               'A higher beam energy weakens every lens and deflector slightly (chromatic response).'),
    ActionSpec('reset_commands', 'Return every command to nominal. Spent acquisitions are not given back.', _schema(),
               'Lenses return to 1.0 through a normal change, so their hysteresis direction can flip.'),
    ActionSpec('acquire', 'Record one camera image. Every image is charged, whatever its quality.',
               _schema(exposure_s=_number(EXPOSURE_RANGE_S, default=0.01),
                       binning={'type': 'integer', 'enum': list(BINNINGS), 'default': 8}),
               'Electrons on the camera scale with exposure; binning trades resolution for counts per pixel.',
               mutates=False),
)


def _validate_params(spec: ActionSpec, params: dict[str, Any]) -> dict[str, Any]:
    """Check ``params`` against the closed schema. Messages name fields of the public schema, never the input."""
    properties = spec.parameters['properties']
    if set(params) - set(properties):
        raise ActionError(f'{spec.name}: unexpected field')
    out = {}
    for key, rule in properties.items():
        if key not in params and 'default' not in rule:
            raise ActionError(f'{spec.name}: missing field {key}')
        value = params.get(key, rule.get('default'))
        kind = rule['type']
        if kind == 'boolean':
            ok = isinstance(value, bool)
        elif kind == 'string':
            ok = isinstance(value, str) and value in rule['enum']
        elif kind == 'integer':
            ok = isinstance(value, int) and not isinstance(value, bool) and value in rule['enum']
        else:                                     # NaN and infinities fail the range comparison
            ok = (isinstance(value, (int, float)) and not isinstance(value, bool)
                  and rule['minimum'] <= value <= rule['maximum'])
        if not ok:
            raise ActionError(f'{spec.name}: {key} is invalid or out of range')
        out[key] = float(value) if kind == 'number' else value
    return out


def _copy_observation(obs: Observation) -> Observation:
    return Observation(deepcopy(obs.summary), {k: v.copy() for k, v in obs.arrays.items()}, obs.image_key, {})


# ---------------------------------------------------------------- estimates and score
def _number_or_error(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ActionError('estimates must be numbers')
    try:
        value = float(value)
    except OverflowError:
        value = math.inf
    if not math.isfinite(value):
        raise ActionError('estimates must be finite')
    return value


def _seal_estimates(estimates: Any, level: str) -> dict[str, dict[str, tuple[float, float]]]:
    """Validated private copy: ``{element: {parameter: (value, one sigma)}}``. A bare value gets sigma 0."""
    if not isinstance(estimates, dict):
        raise ActionError('estimates must be an object')
    sealed: dict[str, dict[str, tuple[float, float]]] = {}
    for element, params in estimates.items():
        known = HIDDEN_PARAMETERS[level].get(element) if isinstance(element, str) else None
        if known is None or not isinstance(params, dict) or any(p not in known for p in params):
            raise ActionError('estimates name an unknown element or parameter')
        for name, value in params.items():
            pair = value if isinstance(value, (list, tuple)) else (value, 0.0)
            if len(pair) != 2:
                raise ActionError('an estimate is a value or a [value, sigma] pair')
            sealed.setdefault(element, {})[name] = (_number_or_error(pair[0]), abs(_number_or_error(pair[1])))
    return sealed


def prior_scale(param: str, nominal: dict[str, float]) -> float:
    """Scoring scale p of one parameter (one sigma of the public as-built spread)."""
    if param == 'half_width_mm':
        return 0.15 * nominal['half_width_mm']
    if param == 'gain_mT_per_unit':
        return 0.10 * nominal['gain_mT_per_unit']
    return {'z_mm': 2.0, 'gain': 0.05, 'rotation_deg': 5.0, 'hysteresis': 0.002}[param]


def score_column_estimates(estimates: dict, truth: dict, nominal: dict) -> dict[str, Any]:
    """The published 2.4 score. A missing estimate gets zero for both terms and stays in the denominator."""
    rows = []
    for element, params in truth.items():
        for param, true in params.items():
            p = prior_scale(param, nominal[element])
            estimate = estimates.get(element, {}).get(param)
            if estimate is None:
                error, accuracy, interval = None, 0.0, 0.0
            else:
                value, sigma = estimate if isinstance(estimate, (list, tuple)) else (estimate, 0.0)
                error, s = float(value) - true, abs(float(sigma))
                accuracy = max(0.0, 1.0 - abs(error) / p)
                interval_score = 4.0 * s + 40.0 * max(0.0, abs(error) - 2.0 * s)
                interval = 1.0 / (1.0 + interval_score / (4.0 * p))
            rows.append({'parameter': f'{element}.{param}', 'error': error, 'scale': p, 'accuracy': accuracy,
                         'interval': interval})
    mean_a = sum(r['accuracy'] for r in rows) / len(rows)
    mean_i = sum(r['interval'] for r in rows) / len(rows)
    return {'total': 0.6 * mean_a + 0.4 * mean_i, 'accuracy': mean_a, 'interval': mean_i, 'rows': rows}


# ---------------------------------------------------------------- instrument
def _normalize_task_exposure_s(exposure_s: float | None) -> float | None:
    if exposure_s is None:
        return None
    if isinstance(exposure_s, bool) or not isinstance(exposure_s, (int, float, np.integer, np.floating)):
        raise ValueError('exposure_s must be a finite number within EXPOSURE_RANGE_S')
    exp_f = float(exposure_s)
    if not math.isfinite(exp_f) or not EXPOSURE_RANGE_S[0] <= exp_f <= EXPOSURE_RANGE_S[1]:
        raise ValueError('exposure_s must be within EXPOSURE_RANGE_S')
    return exp_f


class ColumnInstrument(Instrument):
    """Evaluator-side column: one instance is one episode on one column. Never hand it to a policy.

    Scored runs must go through :func:`run_isolated_column_policy`. ``EvaluatorSession`` / ``run_episode`` can drive
    this class, but they neither isolate policy code nor offer a way to submit estimates, so such a run scores zero.
    """

    name = 'tem_column'

    def __init__(self, manifest: ColumnSplitManifest, max_acquisitions: int = DEFAULT_MAX_ACQUISITIONS,
                 timeout_s: float = 600.0, *, practice_config: PinnedOracleConfig | None = None,
                 exposure_s: float | None = None) -> None:
        if not isinstance(manifest, ColumnSplitManifest):
            raise ColumnManifestError('a private manifest is required')
        if type(max_acquisitions) is not int or not 1 <= max_acquisitions <= ACQUISITION_CEILING:
            raise ValueError('max_acquisitions must be an int from 1 to 3000')
        if practice_config is not None:
            if not isinstance(practice_config, PinnedOracleConfig):
                raise ColumnBridgeError('a PinnedOracleConfig is required')
            if manifest.backend != PRACTICE_BACKEND:
                raise ColumnBridgeError('practice_config is only valid with the pinned_oracle backend')
        self._manifest, self.level = manifest, manifest.level
        self.max_acquisitions, self._timeout_s = max_acquisitions, timeout_s
        self._practice_config = practice_config
        self._exposure_s = _normalize_task_exposure_s(exposure_s)
        self._status = 'new'                      # new -> open -> sealed, or -> void
        self._bridge: SubprocessOracleBridge | None = None
        self._commands = _Commands()
        self._used = 0
        self._last: Observation | None = None
        self._sealed: dict = {}
        self._submitted = False
        self._final: dict | None = None
        self._started = 0.0

    # -- episode -------------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Observation:
        """Open the column. Takes no image. A second call is refused: it would hand back a fresh budget."""
        _refuse_salt()
        if self._status != 'new':
            raise ColumnEpisodeClosed('a column instrument runs one episode; make a new one')
        seed = validate_column_seed(seed, self._manifest)
        self._status = 'void'                     # until the bridge is up
        self._started = time.perf_counter()
        if self._practice_config is not None:
            self._bridge = SubprocessOracleBridge(self._manifest, seed, timeout_s=self._timeout_s,
                                                  practice_config=self._practice_config)
        else:
            self._bridge = SubprocessOracleBridge(self._manifest, seed, timeout_s=self._timeout_s)
        self._status = 'open'
        nominal = NOMINAL_GEOMETRY                # never the worker's copy, which was only compared with it
        hidden = HIDDEN_PARAMETERS[self.level]
        summary = {
            'level': self.level, 'nominal_geometry': deepcopy(nominal), 'lenses': list(LENSES),
            'deflectors': list(DEFLECTORS), 'parameters': {k: list(v) for k, v in hidden.items()},
            'parameter_scales': {k: {p: prior_scale(p, nominal[k]) for p in v} for k, v in hidden.items()},
            'ranges': {'excitation': list(LENS_RANGE), 'deflector_units': list(DEFLECTOR_RANGE),
                       'ht_offset_V': list(HT_RANGE_V), 'exposure_s': list(EXPOSURE_RANGE_S),
                       'binning': list(BINNINGS)}, 'step_dose': 0.0}
        if self._exposure_s is not None:
            summary['exposure_s'] = self._exposure_s
        return self._remember(summary)

    def _budget(self) -> dict[str, int]:
        return {'acquisitions_used': self._used, 'remaining_acquisitions': self.max_acquisitions - self._used}

    def _remember(self, summary: dict[str, Any], arrays: dict[str, np.ndarray] | None = None,
                  image_key: str | None = None) -> Observation:
        self._last = Observation({**summary, **self._budget()}, arrays or {}, image_key, {})
        return _copy_observation(self._last)

    def _require_open(self) -> None:
        if self._status == 'new':
            raise ActionError('the episode has not started')
        if self._status != 'open':
            raise ColumnEpisodeClosed('the column episode is closed')

    def _void(self, message: str) -> ColumnIntegrityError:
        """Fail closed: no more actions, no truth, no score."""
        self._status = 'void'
        if self._bridge is not None:
            self._bridge.terminate()
        return ColumnIntegrityError(message)

    def observe(self) -> Observation:
        """A copy of the latest observation. Never takes or charges an image."""
        self._require_open()
        return _copy_observation(self._last)

    def list_actions(self) -> list[ActionSpec]:
        return deepcopy(list(_ACTIONS))

    def act(self, action: str, /, **params: Any) -> Observation:
        # Positional-only, so fields called 'self' or 'action' reach the schema check and are refused there.
        self._require_open()
        spec = next((s for s in _ACTIONS if s.name == action), None)
        if spec is None:
            raise ActionError('unknown action')
        values = _validate_params(spec, params)
        if action == 'acquire':
            return self._acquire(**values)
        target = self._commands.after(action, values)
        try:
            reply = self._bridge.command(action, values)
        except ColumnOracleError:
            # No image can have been taken on this route; if one was, or the command was half applied, the counter and
            # command checks of the next request catch it.
            raise ActionError(f'{action}: the instrument could not apply the command') from None
        except ColumnBridgeError:
            raise self._void('oracle worker was lost; episode terminated') from None
        self._commands = target
        if reply.get('commands') != target.public() or reply.get('acquisitions') != self._used:
            raise self._void('oracle and command ledger disagree; episode terminated')
        return self._remember({'commands': target.public(), 'step_dose': 0.0})

    def _acquire(self, exposure_s: float, binning: int) -> Observation:
        if self._exposure_s is not None and not math.isclose(exposure_s, self._exposure_s, rel_tol=0.0, abs_tol=1e-12):
            raise ActionError('acquire: exposure_s does not match task exposure_s')
        if self._used >= self.max_acquisitions:
            raise ActionError('acquire: the acquisition budget is spent')
        self._used += 1                           # charged before it runs, so a failure can only over-count
        npx = CAMERA_PX // binning
        try:
            reply, image = self._bridge.acquire(exposure_s, binning, self._commands.public())
            frame = {k: float(reply['frame'][k]) for k in _FRAME_FIELDS}
            valid = (image.shape == (npx, npx) and image.dtype == np.dtype('<u4') and frame['binning'] == binning
                     and frame['exposure_s'] == exposure_s and frame['electrons'] > 0
                     and reply['acquisitions'] == self._used)
        except Exception:
            valid = False
        if not valid:
            raise self._void('acquisition accounting is uncertain; episode terminated') from None
        total = int(image.sum(dtype=np.uint64))
        return self._remember(
            {'commands': self._commands.public(), 'pixel_size_m': frame['pixel_size_m'], 'binning': binning,
             'exposure_s': exposure_s, 'beam_current_A': frame['beam_current_A'], 'electrons': frame['electrons'],
             'step_dose': frame['electrons'], 'total_counts': total, 'quality_ok': total >= MIN_QUALITY_COUNTS},
            {'camera': image}, 'camera')

    def state(self) -> dict[str, Any]:
        """Rebuilt from the command ledger; the oracle's own state never leaves its worker."""
        return {**self._commands.public(), **self._budget()}

    # -- sealing and scoring -------------------------------------------------------------
    def submit(self, estimates: dict[str, Any]) -> dict[str, Any]:
        """Seal ``{element: {parameter: value | [value, sigma]}}`` and end the episode. Returns a receipt only."""
        self._require_open()
        self._sealed = _seal_estimates(estimates, self.level)      # malformed input leaves the episode open
        self._submitted = True
        self.close()
        return {'sealed': True, 'n_estimates': sum(map(len, self._sealed.values())), **self._budget()}

    def close(self) -> None:
        """Stop the oracle, then reconcile its count with the ledger. Safe to call again."""
        if self._status != 'open':
            if self._status == 'new':
                self._status = 'void'
            return
        self._status = 'sealed'
        try:
            final = self._bridge.close()
        except (ColumnBridgeError, ColumnOracleError):
            raise self._void('oracle worker was lost at close; episode cannot be scored') from None
        try:
            self._bridge.command('reset_commands', {})
        except ColumnEpisodeClosed:
            pass
        else:
            raise self._void('oracle worker still answers after close')
        if final.get('acquisitions') != self._used:
            raise self._void('oracle and ledger acquisition counts differ; episode cannot be scored')
        try:
            truth = {el: {p: _number_or_error(final['truth'][el][p]) for p in params}
                     for el, params in HIDDEN_PARAMETERS[self.level].items()}
            timings = self._bridge.cache.timings
            timings.update({k: float(final['timings'][k]) for k in ('compile_s', 'acquire_s', 'cpu_s')})
        except Exception:
            raise self._void('oracle worker sent a malformed final frame') from None
        timings['wall_s'] = time.perf_counter() - self._started
        self._final = {'truth': truth, 'nominal': deepcopy(NOMINAL_GEOMETRY), 'acquisitions': self._used}

    @property
    def submitted(self) -> bool:
        return self._submitted

    @property
    def sealed_estimates(self) -> dict[str, dict[str, tuple[float, float]]]:
        return deepcopy(self._sealed)

    @property
    def timings(self) -> dict[str, float]:
        return dict(self._bridge.cache.timings) if self._bridge is not None else {}

    @property
    def oracle_attestation(self) -> dict[str, Any]:
        """How the oracle worker started (environment names, command line, cold cache). Evaluator only."""
        return deepcopy(self._bridge.attestation) if self._bridge is not None else {}

    def hidden_state(self) -> dict[str, Any]:
        """Truth, available only after a clean close."""
        if self._status == 'void':
            raise ColumnIntegrityError('the episode is void; there is no score')
        if self._final is None:
            raise ColumnTruthLocked('truth is locked until the episode is closed')
        return deepcopy(self._final)


class ColumnInversionTask(Task):
    """Estimate the as-built column from camera images. ``config()`` and ``public()`` carry public settings only."""
    name = 'column_inversion'
    metric_key, metric_sign = 'acquisitions_used', -1.0       # public tie-breaker; accuracy is never shown to a policy
    description = (
        'You operate a 300 kV TEM column whose as-built geometry deviates from its public design. Element positions, '
        'lens field half-widths and gains, and deflector gains and coil rotations are hidden (the first observation '
        'lists the names, design values and scales). You can change lens excitations, deflector currents, the '
        'calibration specimen and a small high-tension offset, and record camera images. Goal: estimate every listed '
        'parameter with an honest one-sigma uncertainty, from as few images as possible.\n'
        'Every image is charged, including dark or clipped ones. reset_commands does not give images back. The number '
        'of images is the tie-breaker between equal scores.\n'
        'Physics hints: lens strength grows with the square of the field times its width, so width and gain trade off '
        'in a single setting; position shows up through the distances between elements, so vary neighbouring lenses. '
        'A deflector shift is its gain times the angular transport below it.')

    def __init__(self, manifest: ColumnSplitManifest, max_steps: int = 1000,
                 max_acquisitions: int = DEFAULT_MAX_ACQUISITIONS, timeout_s: float = 600.0, *,
                 practice_config: PinnedOracleConfig | None = None,
                 exposure_s: float | None = None) -> None:
        if practice_config is not None:
            if not isinstance(practice_config, PinnedOracleConfig):
                raise ColumnBridgeError('a PinnedOracleConfig is required')
            if manifest.backend != PRACTICE_BACKEND:
                raise ColumnBridgeError('practice_config is only valid with the pinned_oracle backend')
        self._manifest, self.level = manifest, manifest.level
        self.max_steps, self.max_acquisitions, self._timeout_s = max_steps, max_acquisitions, timeout_s
        self._practice_config = practice_config
        self._exposure_s = _normalize_task_exposure_s(exposure_s)

    def config(self) -> dict:
        cfg = {'level': self.level, 'max_steps': self.max_steps, 'max_acquisitions': self.max_acquisitions}
        if self._exposure_s is not None:
            cfg['exposure_s'] = self._exposure_s
        return cfg

    def make_instrument(self, seed: int) -> ColumnInstrument:
        """``seed`` is deliberately unused here; only ``reset`` sees it, behind the manifest."""
        if self._practice_config is not None:
            return ColumnInstrument(self._manifest, self.max_acquisitions, self._timeout_s,
                                    practice_config=self._practice_config, exposure_s=self._exposure_s)
        return ColumnInstrument(self._manifest, self.max_acquisitions, self._timeout_s, exposure_s=self._exposure_s)

    def ground_truth_score(self, instrument: ColumnInstrument) -> dict:
        """Closes the episode first if needed, so asking for the score always ends it."""
        instrument.close()
        hidden = instrument.hidden_state()
        result = score_column_estimates(instrument.sealed_estimates, hidden['truth'], hidden['nominal'])
        rows = result.pop('rows')
        return {**result, 'n_parameters': len(rows), 'n_missing': sum(r['error'] is None for r in rows),
                'submitted': instrument.submitted, 'acquisitions': hidden['acquisitions'],
                'timings': instrument.timings}


# ---------------------------------------------------------------- isolated policy process
_DENIED_IMPORTS = ('mic_agent', 'mlm3', 'tem_twin3', 'emtwin', 'edmore_emtwin', 'DTMicroscope', 'tem_gym')


class _PolicyEnv:
    """All a policy script gets. ``act`` returns a dict: ok, error, summary, arrays, image_key, state."""

    def __init__(self, recv, send, task, actions, first, timeout_s=None):
        self._recv, self._send = recv, send
        self.task, self.actions, self.first_observation = task, actions, first
        self.policy_report, self.timings = {}, {'design_s': 0.0, 'solve_s': 0.0}
        self._deadline = (time.monotonic() + float(timeout_s)) if timeout_s is not None else None

    def time_left_s(self) -> float:
        """Remaining sandbox wall-clock seconds, matching the parent's episode deadline."""
        return math.inf if self._deadline is None else max(0.0, self._deadline - time.monotonic())

    def act(self, name, /, **params):             # actions have a field called 'name' themselves
        self._send({'op': 'call', 'name': name, 'args': params})
        reply, arrays = self._recv()
        return {**reply, 'arrays': arrays}

    @contextmanager
    def timed(self, bucket):
        """``with env.timed('design_s')`` or ``'solve_s'``: self-reported time, kept apart from measured time."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.timings[bucket] += time.perf_counter() - start

    def report(self, **values):
        """Attach JSON diagnostics (e.g. identifiability labels) to the result; they are never scored."""
        self.policy_report.update(values)


class _DeniedImports:
    """Import hook: oracle, scorer and harness packages do not exist in the policy process."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split('.')[0] in DENIED:
            raise ImportError('module is not available to a policy')
        return None


def _policy_child_main():
    recv, send = _child_channel()
    # The file system is what keeps these packages out. The import hook below only gives honest policies a clear error.
    entries = {n for p in sys.path if p.endswith('-packages') and os.path.isdir(p) for n in os.listdir(p)}
    attestation = {**_attest(HOME_EMPTY, CACHE_EMPTY, DENIED), 'package_entries': sorted(entries),
                   'denied_findable': sorted(n for n in DENIED if importlib.util.find_spec(n) is not None)}
    sys.meta_path.insert(0, _DeniedImports)
    send({'op': 'ready', 'attestation': attestation})
    init, arrays = recv()
    env = _PolicyEnv(recv, send, init['task'], init['actions'], {**init['observation'], 'arrays': arrays},
                     timeout_s=init.get('timeout_s'))
    try:
        namespace = {'__name__': 'column_policy'}
        exec(compile(init['source'], '<policy>', 'exec'), namespace)
        estimates = namespace[init['entrypoint']](env)
        send({'op': 'submit', 'estimates': estimates, 'report': env.policy_report,
              'timings': {**env.timings, 'cpu_s': time.process_time()}})
    except Exception as exc:
        send({'op': 'error', 'kind': type(exc).__name__})


# The bootstrap arrives on stdin, so this command line is the same for every run and names nothing.
POLICY_WORKER_ARGV = (sys.executable, '-I', '-B', '-c', 'import sys;b=sys.stdin.buffer;'
                      'exec(compile(b.read(int.from_bytes(b.read(4),"big")),"<boot>","exec"))')


def _policy_bootstrap() -> bytes:
    """Self-contained source of the policy worker: framing, the policy's handle and its main loop, nothing else."""
    parts = ['import os', "HOME_EMPTY = os.listdir(os.environ['HOME']) == []",
             "CACHE_EMPTY = os.listdir(os.environ['NUMBA_CACHE_DIR']) == []",
             'import importlib.util, json, math, struct, sys, time',
             'from contextlib import contextmanager', 'import numpy as np',
             f'DENIED = {_DENIED_IMPORTS!r}']
    parts += [inspect.getsource(o) for o in (_require_finite, _require_finite_array, _json_scalar, _encode_frame,
                                             _reject_constant, _decode_frame, _child_channel, _attest, _PolicyEnv,
                                             _DeniedImports, _policy_child_main)]
    source = '\n'.join(parts + ['_policy_child_main()']).encode()
    return len(source).to_bytes(4, 'big') + source


@dataclass
class IsolatedColumnResult:
    """Evaluator-side record of one isolated run. It holds the score, so it must not reach another arm's policy."""
    status: str                                   # completed, policy_error, policy_timeout, invalid_submission
    estimates: dict
    acquisitions: int
    steps: int
    rejected_calls: int
    score: dict
    timings: dict[str, dict[str, float]]          # {'oracle': buckets, 'policy': buckets}
    policy_report: dict
    policy_attestation: dict
    oracle_attestation: dict
    error: str | None = None
    policy_sha256: str = ''                       # of the exact source text that ran; the receipt for Gate G1
    gate_g1_verified: bool = False


def _policy_reply(instrument: ColumnInstrument, obs: Observation | None, error: str | None) -> tuple[dict, dict]:
    if obs is None:
        return {'ok': False, 'error': error, 'summary': {}, 'image_key': None, 'state': instrument.state()}, {}
    return ({'ok': True, 'error': None, 'summary': obs.summary, 'image_key': obs.image_key,
             'state': instrument.state()}, obs.arrays)


def run_isolated_column_policy(task: ColumnInversionTask, policy: str | Path, seed: int, *,
                               entrypoint: str = 'policy', timeout_s: float = 3600.0,
                               gate_g1: GateG1Approval | None = None) -> IsolatedColumnResult:
    """Run a policy script on one column, with the policy in its own fresh interpreter and its own namespaces.

    This is the only route for scored runs. It needs ``bwrap`` and a tmpfs ``/dev/shm`` and fails closed without them,
    and while ``MIC_BENCH_SALT`` is set. The sandbox cannot stop a policy that carries its own copy of a public column
    generator, so running ``PRACTICE_BACKEND`` enforces **Gate G1** (``gate_g1`` must match ``policy_sha256`` and
    ``entrypoint``, and ``task`` must carry a verified :class:`PinnedOracleConfig`).

    ``policy`` is a ``Path`` to a Python file or its source text. It defines ``entrypoint(env)``, which drives the
    column with ``env.act(name, **params)`` and returns the estimates. The script is sent as text, so its path does
    not cross either. The order at the end is fixed: receive estimates, end the policy process and revoke its pipes,
    seal, end the oracle, reconcile, and only then read truth and score.

    A policy that fails or runs out of ``timeout_s`` is scored with no estimates, and ``status`` says so. Uncertain
    acquisition accounting raises :class:`ColumnIntegrityError` and gives no score.
    """
    _refuse_salt()
    source = policy.read_bytes().decode('utf-8') if isinstance(policy, Path) else policy     # no newline translation
    policy_sha256 = hashlib.sha256(source.encode('utf-8')).hexdigest()
    gate_g1_verified = False
    if task._manifest.backend == PRACTICE_BACKEND:
        _verify_gate_g1(gate_g1, policy_sha256, entrypoint)
        if task._practice_config is None:
            raise ColumnBridgeError('this oracle backend is not enabled; provide a verified PinnedOracleConfig to run pinned_oracle')
        validate_pinned_oracle_config(task._practice_config)
        gate_g1_verified = True
    elif task._practice_config is not None:
        raise ColumnBridgeError('practice_config is only valid with the pinned_oracle backend')
    elif gate_g1 is not None:
        _verify_gate_g1(gate_g1, policy_sha256, entrypoint)
        gate_g1_verified = True
    started = time.perf_counter()
    deadline = time.monotonic() + timeout_s
    _find_bwrap()                                 # this and the cache come first: no oracle starts if one is missing
    instrument = task.make_instrument(seed)
    child = cache = None
    steps = rejected = 0
    status, error, final, attestation = 'completed', None, {}, {}
    try:
        cache = allocate_cold_numba_cache()
        cache.require_tmpfs()
        first = instrument.reset(seed)
        child = _FramedChild(POLICY_WORKER_ARGV, cache, sandbox=True)
        try:
            child.send_bytes(_policy_bootstrap(), 60.0)
            attestation = child.recv(60.0)[0]['attestation']
            clean = _attested(attestation, POLICY_WORKER_ARGV, _POLICY_ENV_NAMES, sandboxed=True)
        except Exception:
            raise ColumnBridgeError('policy worker failed to start') from None
        if not clean:
            raise ColumnBridgeError('policy worker did not start clean')
        cache.cold_start_verified = True
        public = task.public()
        reply, arrays = _policy_reply(instrument, first, None)
        message = {'task': {'name': public.name, 'description': public.description, **task.config()},
                   'actions': [{'name': s.name, 'description': s.description, 'physics': s.physics,
                                'parameters': s.parameters} for s in instrument.list_actions()],
                   'observation': reply, 'source': source, 'entrypoint': entrypoint,
                   'timeout_s': max(0.0, float(deadline - time.monotonic()))}
        while True:
            try:
                child.send_bytes(_encode_frame(message, arrays), max(0.0, deadline - time.monotonic()))
                request, _ = child.recv(max(0.0, deadline - time.monotonic()))
            except TimeoutError:
                status, error = 'policy_timeout', 'the policy ran out of time'
                break
            except Exception:
                status, error = 'policy_error', 'the policy process broke the protocol or exited'
                break
            op = request.get('op')
            if op == 'submit':
                final = request
                break
            name, args = request.get('name'), request.get('args')
            if op != 'call' or not isinstance(name, str) or not isinstance(args, dict):
                status = 'policy_error'
                error = f'the policy raised {str(request.get("kind"))[:80]}' if op == 'error' else 'unknown request'
                break
            steps += 1
            try:
                if steps > task.max_steps:
                    raise ActionError('step budget spent')
                obs, problem = instrument.act(name, **args), None
            except ActionError as exc:            # written by this module, safe to show
                obs, problem, rejected = None, str(exc), rejected + 1
            message, arrays = _policy_reply(instrument, obs, problem)
        # Policy first: gone, with both pipes closed, before anything is sealed or any truth exists here.
        child.revoke()
        if not child.revoked:
            raise ColumnIntegrityError('policy process could not be stopped')
        if status == 'completed':
            try:
                instrument.submit(final.get('estimates'))
            except ActionError as exc:
                status, error = 'invalid_submission', str(exc)
        instrument.close()
        hidden = instrument.hidden_state()
        estimates = instrument.sealed_estimates
        score = score_column_estimates(estimates, hidden['truth'], hidden['nominal'])
    finally:
        if child is not None:
            child.revoke()
        elif cache is not None:
            cache.cleanup()
        instrument.close()
    reported = final.get('timings') if isinstance(final.get('timings'), dict) else {}
    for key in ('design_s', 'solve_s', 'cpu_s'):  # self-reported by the policy
        value = reported.get(key)
        try:
            cache.timings[key] = max(0.0, _number_or_error(value))
        except ActionError:                       # missing or nonsense: the bucket stays at zero
            pass
    cache.timings['wall_s'] = time.perf_counter() - started
    report = final.get('report')
    return IsolatedColumnResult(status, estimates, hidden['acquisitions'], steps, rejected, score,
                                {'oracle': instrument.timings, 'policy': dict(cache.timings)},
                                report if isinstance(report, dict) else {}, attestation,
                                instrument.oracle_attestation, error, policy_sha256, gate_g1_verified)


if __name__ == '__main__':
    if sys.argv[1:] != ['--oracle-worker']:
        raise SystemExit('usage: python -I -B -m mic_agent.column_instrument --oracle-worker')
    raise SystemExit(_oracle_worker_main())
