"""
HGA_Plotter class for loading and visualizing High Gamma Activity data.

This module provides a class for loading HGA data from BIDS-style epoch derivatives
and preparing it for visualization on brain surfaces.

Author: Assistant
Date: 2026-01-26
"""

# Standard library
import os
import re
import sys
import ctypes
import warnings
from pathlib import Path
from collections import Counter
from typing import List, Dict, Optional, Union, Tuple, Literal
from dataclasses import dataclass, field

# ── Rendering backend selection (must run before importing VTK / PyVista) ──
# Brain surfaces are drawn off-screen with VTK/PyVista. The backend is chosen
# via the BRAIN_RENDER_BACKEND env var (set it BEFORE importing this module):
#   * 'software' (DEFAULT) — CPU llvmpipe. Works everywhere, including GPU-less
#       interactive/login nodes and Jupyter. Slow, but maximally compatible.
#   * 'egl'      — GPU hardware rendering, headless (vtkEGLRenderWindow). Needs a
#       GPU node (sbatch --gres=gpu:1) but NO X display. Use for fast batch /
#       animation-frame rendering.
#   * 'osmesa'   — CPU off-screen Mesa (vtkOSOpenGLRenderWindow); no GPU, no X.
# libEGL/vtkEGLRenderWindow warnings are emitted at the C level and cannot be
# caught by Python's warnings module, so C stderr is also redirected below.
os.environ['VTK_SILENCE_GET_VOID_POINTER_WARNINGS'] = '1'

BRAIN_RENDER_BACKEND = os.environ.get('BRAIN_RENDER_BACKEND', 'software').strip().lower()


def _configure_render_backend(backend: str) -> str:
    """Set VTK/PyVista env vars for the requested off-screen backend.

    Must run before ``import vtk`` / ``import pyvista``. Only sets environment;
    the backend that VTK *actually* selects is verified later by
    :func:`_log_render_backend_once` via the render window class name.
    """
    os.environ['PYVISTA_OFF_SCREEN'] = 'true'
    os.environ.setdefault('PYVISTA_MULTI_SAMPLES', '1')
    if backend == 'egl':
        # GPU, headless. Let VTK's object factory pick the EGL window and make
        # sure nothing forces software GL.
        os.environ.pop('LIBGL_ALWAYS_SOFTWARE', None)
        os.environ.pop('MESA_GL_VERSION_OVERRIDE', None)
        os.environ['PYVISTA_USE_EGL'] = 'true'
        os.environ['VTK_DEFAULT_OPENGL_WINDOW'] = 'vtkEGLRenderWindow'
    elif backend == 'osmesa':
        # CPU off-screen Mesa (no GPU, no X).
        os.environ.pop('LIBGL_ALWAYS_SOFTWARE', None)
        os.environ.pop('MESA_GL_VERSION_OVERRIDE', None)
        os.environ['PYVISTA_USE_EGL'] = 'false'
        os.environ['VTK_DEFAULT_OPENGL_WINDOW'] = 'vtkOSOpenGLRenderWindow'
    else:  # 'software' (default) — CPU llvmpipe, maximally compatible
        os.environ['LIBGL_ALWAYS_SOFTWARE'] = '1'
        os.environ['MESA_GL_VERSION_OVERRIDE'] = '3.3'
        os.environ['PYVISTA_USE_EGL'] = 'false'
        os.environ.pop('VTK_DEFAULT_OPENGL_WINDOW', None)
    return backend


_configure_render_backend(BRAIN_RENDER_BACKEND)

def _suppress_c_stderr():
    """Redirect C-level stderr to /dev/null to suppress libEGL/VTK warnings."""
    try:
        libc = ctypes.CDLL(None)
        c_stderr = ctypes.c_void_p.in_dll(libc, 'stderr')
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        orig_stderr_fd = os.dup(2)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
        return orig_stderr_fd
    except Exception:
        return None

def _restore_c_stderr(orig_stderr_fd):
    """Restore original C-level stderr."""
    if orig_stderr_fd is not None:
        try:
            os.dup2(orig_stderr_fd, 2)
            os.close(orig_stderr_fd)
        except Exception:
            pass

# Core scientific stack
import numpy as np
import pandas as pd

# Neuroimaging / signal processing
import mne
from mne_bids import BIDSPath
from mne.surface import read_surface
from mne.viz import Brain
from ieeg.viz.mri import force2frame

# Data handling
import h5py
from tqdm import tqdm

# PyVista off-screen / backend env vars were already applied by
# _configure_render_backend() above (must precede `import pyvista`).

# Suppress C stderr during pyvista import (catches libEGL warnings)
_orig_stderr = _suppress_c_stderr()
import pyvista as pv
pv.global_theme.jupyter_backend = 'static'            # avoid Qt/trame backends

# Suppress VTK's own warning output window
try:
    import vtk
    vtk_out = vtk.vtkFileOutputWindow()
    vtk_out.SetFileName(os.devnull)
    vtk.vtkOutputWindow.SetInstance(vtk_out)
except Exception:
    pass

_restore_c_stderr(_orig_stderr)

# One-time report of the render backend VTK actually selected (ground truth).
_BACKEND_LOGGED = False

# GL renderer substrings that indicate CPU/software rasterization (not a GPU).
_SOFTWARE_GL_MARKERS = ('llvmpipe', 'softpipe', 'swrast', 'software', 'lavapipe')


def _log_render_backend_once(plotter):
    """Log, once, the render backend VTK actually selected — the ground truth.

    The render-*window class* alone is not a CPU-vs-GPU signal: VTK 9.5's object
    factory returns ``vtkEGLRenderWindow`` even in software mode, where
    ``LIBGL_ALWAYS_SOFTWARE=1`` just forces Mesa llvmpipe (CPU) *under* that EGL
    window. The true signal is the OpenGL renderer string (``llvmpipe`` = CPU vs
    ``NVIDIA ...`` = GPU), which is only populated after the GL context is
    initialized — so we force one ``Render()`` and read ``ReportCapabilities()``.
    Best-effort: on nodes that can't render at all (e.g. a GPU-less login node)
    it degrades to the window class name and never raises.

    ``plotter`` is a live PyVista plotter (e.g. ``brain._renderer.plotter``).
    """
    global _BACKEND_LOGGED
    if _BACKEND_LOGGED:
        return
    _BACKEND_LOGGED = True
    window_class = '<unknown>'
    gl_renderer = '<unknown>'
    try:
        rw = plotter.render_window
        window_class = rw.GetClassName()
        _o = _suppress_c_stderr()
        try:
            rw.Render()  # initialize the GL context so capabilities are populated
            for line in rw.ReportCapabilities().splitlines():
                if line.strip().lower().startswith('opengl renderer string'):
                    gl_renderer = line.split(':', 1)[1].strip()
                    break
        finally:
            _restore_c_stderr(_o)
    except Exception as exc:  # never let logging break rendering
        if gl_renderer == '<unknown>':
            gl_renderer = f'<probe failed: {exc}>'
    is_software = any(m in gl_renderer.lower() for m in _SOFTWARE_GL_MARKERS)
    mode = 'CPU/software' if is_software else ('GPU' if gl_renderer not in
           ('<unknown>',) and not gl_renderer.startswith('<') else 'unknown')
    print(f"[brain-render] backend requested={BRAIN_RENDER_BACKEND!r} "
          f"window={window_class} gl_renderer={gl_renderer!r} -> {mode}",
          file=sys.stderr)
    if BRAIN_RENDER_BACKEND == 'egl' and is_software:
        # Use print (module sets warnings.filterwarnings('ignore')).
        print(
            "[brain-render] WARNING: BRAIN_RENDER_BACKEND=egl but the OpenGL "
            f"renderer is software ({gl_renderer!r}); rendering on CPU. On SLURM "
            "ensure the job has a GPU (--gres=gpu:1) on a GPU partition "
            "(e.g. gpu-common).",
            file=sys.stderr,
        )

# Plotting
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import matplotlib.ticker as ticker
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.cm import ScalarMappable

# Base class
# from .base_plotter import Data_Plotter
try:
    from .base_plotter import Data_Plotter
except ImportError:
    try:
        from base_plotter import Data_Plotter   # in case it's just a path issue
    except ImportError:
        # base_plotter.py isn't available here. HGA_Plotter's own data-loading
        # pipeline won't work, but plot_hga_brain / _add_density_layer and the
        # rest of the standalone plotting functions don't depend on it.
        class Data_Plotter:
            pass

# MNE 3D backend configuration
mne.viz.set_3d_backend('notebook')                    # MNE 3D in-notebook static backend

warnings.filterwarnings("ignore")


# =============================================================================
# Type definitions
# =============================================================================
DataType = Literal['power', 'sig', 'diff', 'zscore']
DiffType = Literal['condition', 'stimType', 'neighborhood', 'neighborhoodNonword']
Phase = Literal['baseline', 'Cue', 'Stimulus', 'UP', 'Delay', 'Response']
Condition = Literal['Decision', 'Passive', 'Repeat']
NormalizeType = Literal['minmax', 'zscore', 'baseline']
DiffDataGroup = Literal['act', 'bsl', 'diff']  # For accessing diff data: act=greater group, bsl=lesser group, diff=difference


# =============================================================================
# Data classes for structured storage
# =============================================================================
@dataclass
class ElectrodeMetadata:
    """Stores metadata for electrodes."""
    names: List[str]                    # Full channel names (subject_channel)
    positions: Optional[np.ndarray]     # (n_electrodes, 3) in native MNI space (meters)
    positions_fsaverage: Optional[np.ndarray]  # (n_electrodes, 3) in fsaverage MRI space (mm)
    rois: Optional[List[str]]           # ROI labels for each electrode
    hemis: Optional[List[str]]          # Hemisphere ('L' or 'R') for each electrode
    subjects: List[str]                 # Subject ID for each electrode
    
    def __len__(self):
        return len(self.names)


@dataclass
class HGAData:
    """Stores HGA data for a single condition/phase combination."""
    data: np.ndarray                    # (n_electrodes, n_times)
    times: np.ndarray                   # (n_times,) time vector
    sfreq: float                        # Sampling frequency
    metadata: ElectrodeMetadata         # Electrode metadata
    mask: Optional[np.ndarray] = None   # (n_electrodes, n_times) significance mask, 1=significant
    
    @property
    def n_electrodes(self) -> int:
        return self.data.shape[0]
    
    @property
    def n_times(self) -> int:
        return self.data.shape[-1]


@dataclass 
class HGADiffData:
    """
    Stores HGA difference data for a single phase/direction combination.
    
    Contains three data arrays:
    - data: The difference (act - bsl)
    - data_act: The "active" group (greater in the direction, e.g., Nonword for NwWd)
    - data_bsl: The "baseline" group (lesser in the direction, e.g., Word for NwWd)
    
    Use `get_data(group)` method to access specific data group.
    """
    data: np.ndarray                    # (n_electrodes, n_times) - difference data (act - bsl)
    data_act: np.ndarray                # (n_electrodes, n_times) - active/greater group
    data_bsl: np.ndarray                # (n_electrodes, n_times) - baseline/lesser group
    times: np.ndarray                   # (n_times,) time vector
    sfreq: float                        # Sampling frequency
    metadata: ElectrodeMetadata         # Electrode metadata
    direction: str                      # e.g., 'DecRep', 'NwWd', 'HdLd'
    diff_type: str                      # 'condition', 'stimType', or 'neighborhoodNonword'
    condition: Optional[str]            # For stimType/neighborhoodNonword diff (e.g., 'Decision', 'Repeat')
    mask: Optional[np.ndarray] = None   # (n_electrodes, n_times) significance mask, 1=significant
    
    @property
    def n_electrodes(self) -> int:
        return self.data.shape[0]
    
    @property
    def n_times(self) -> int:
        return self.data.shape[-1]
    
    def get_group_data(self, group: str = 'diff') -> np.ndarray:
        """
        Get data for a specific group.
        
        Parameters
        ----------
        group : str
            Which data to return:
            - 'act': Active/greater group (e.g., Nonword for NwWd, Decision for DecRep)
            - 'bsl': Baseline/lesser group (e.g., Word for NwWd, Repeat for DecRep)
            - 'diff': Difference data (act - bsl), default
            
        Returns
        -------
        np.ndarray
            Data array of shape (n_electrodes, n_times).
        """
        if group == 'act':
            return self.data_act
        elif group == 'bsl':
            return self.data_bsl
        elif group == 'diff':
            return self.data
        else:
            raise ValueError(f"Unknown group: {group}. Must be 'act', 'bsl', or 'diff'.")


@dataclass
class HGAStats:
    """
    Stores HGA statistics (min/max values) at different levels.
    
    Attributes
    ----------
    global_min : float
        Global minimum HGA value across all data.
    global_max : float
        Global maximum HGA value across all data.
    by_phase : Dict[str, Tuple[float, float]]
        Min/max values for each phase. Keys are phase names,
        values are (min, max) tuples.
    by_condition : Dict[str, Tuple[float, float]]
        Min/max values for each condition. Keys are condition names,
        values are (min, max) tuples.
    by_direction : Dict[str, Tuple[float, float]]
        Min/max values for each direction (for diff data). Keys are direction names,
        values are (min, max) tuples.
    by_phase_condition : Dict[Tuple[str, str], Tuple[float, float]]
        Min/max values for each (phase, condition) combination.
        Keys are (phase, condition) tuples, values are (min, max) tuples.
    by_phase_direction : Dict[Tuple[str, str], Tuple[float, float]]
        Min/max values for each (phase, direction) combination (for condition diff).
        Keys are (phase, direction) tuples, values are (min, max) tuples.
    by_phase_condition_direction : Dict[Tuple[str, str, str], Tuple[float, float]]
        Min/max values for each (phase, condition, direction) combination (for stimType diff).
        Keys are (phase, condition, direction) tuples, values are (min, max) tuples.
    """
    global_min: float = field(default=np.inf)
    global_max: float = field(default=-np.inf)
    by_phase: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    by_condition: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    by_direction: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    by_phase_condition: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict)
    by_phase_direction: Dict[Tuple[str, str], Tuple[float, float]] = field(default_factory=dict)
    by_phase_condition_direction: Dict[Tuple[str, str, str], Tuple[float, float]] = field(default_factory=dict)
    
    def update_global(self, data: np.ndarray):
        """Update global min/max from data array."""
        finite_data = data[np.isfinite(data)]
        if finite_data.size > 0:
            self.global_min = min(self.global_min, float(np.min(finite_data)))
            self.global_max = max(self.global_max, float(np.max(finite_data)))
    
    def update_by_key(self, key, data: np.ndarray, stat_dict: Dict):
        """Update min/max for a specific key in the given dictionary."""
        finite_data = data[np.isfinite(data)]
        if finite_data.size == 0:
            return
        data_min = float(np.min(finite_data))
        data_max = float(np.max(finite_data))
        if key in stat_dict:
            old_min, old_max = stat_dict[key]
            stat_dict[key] = (min(old_min, data_min), max(old_max, data_max))
        else:
            stat_dict[key] = (data_min, data_max)
    
    def get_global(self) -> Tuple[float, float]:
        """Get global (min, max) tuple."""
        return (self.global_min, self.global_max)
    
    def get_by_phase(self, phase: str) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific phase."""
        return self.by_phase.get(phase)
    
    def get_by_condition(self, condition: str) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific condition."""
        return self.by_condition.get(condition)
    
    def get_by_direction(self, direction: str) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific direction."""
        return self.by_direction.get(direction)
    
    def get_by_phase_condition(self, phase: str, condition: str) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific phase and condition."""
        return self.by_phase_condition.get((phase, condition))
    
    def get_by_phase_direction(self, phase: str, direction: str) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific phase and direction."""
        return self.by_phase_direction.get((phase, direction))
    
    def get_by_phase_condition_direction(
        self, phase: str, condition: str, direction: str
    ) -> Optional[Tuple[float, float]]:
        """Get (min, max) for a specific phase, condition, and direction."""
        return self.by_phase_condition_direction.get((phase, condition, direction))
    
    def summary(self) -> str:
        """Return a summary string of the statistics."""
        lines = [
            f"HGA Statistics Summary",
            f"=" * 40,
            f"Global: min={self.global_min:.4f}, max={self.global_max:.4f}",
            f"",
        ]
        
        if self.by_phase:
            lines.append("By Phase:")
            for phase, (vmin, vmax) in sorted(self.by_phase.items()):
                lines.append(f"  {phase}: [{vmin:.4f}, {vmax:.4f}]")
            lines.append("")
        
        if self.by_condition:
            lines.append("By Condition:")
            for cond, (vmin, vmax) in sorted(self.by_condition.items()):
                lines.append(f"  {cond}: [{vmin:.4f}, {vmax:.4f}]")
            lines.append("")
        
        if self.by_direction:
            lines.append("By Direction:")
            for direction, (vmin, vmax) in sorted(self.by_direction.items()):
                lines.append(f"  {direction}: [{vmin:.4f}, {vmax:.4f}]")
            lines.append("")
        
        if self.by_phase_condition:
            lines.append("By Phase+Condition:")
            for (phase, cond), (vmin, vmax) in sorted(self.by_phase_condition.items()):
                lines.append(f"  {phase}/{cond}: [{vmin:.4f}, {vmax:.4f}]")
            lines.append("")
        
        if self.by_phase_direction:
            lines.append("By Phase+Direction:")
            for (phase, direction), (vmin, vmax) in sorted(self.by_phase_direction.items()):
                lines.append(f"  {phase}/{direction}: [{vmin:.4f}, {vmax:.4f}]")
            lines.append("")
        
        if self.by_phase_condition_direction:
            lines.append("By Phase+Condition+Direction:")
            for (phase, cond, direction), (vmin, vmax) in sorted(self.by_phase_condition_direction.items()):
                lines.append(f"  {phase}/{cond}/{direction}: [{vmin:.4f}, {vmax:.4f}]")
        
        return '\n'.join(lines)


# =============================================================================
# Main HGA_Plotter class
# =============================================================================
class HGA_Plotter(Data_Plotter):
    """
    A class for loading and visualizing High Gamma Activity (HGA) data.
    
    This class handles loading HGA epoch data from BIDS-style derivatives,
    supporting four data types:
    - 'power': Raw power envelope data
    - 'sig': Statistically significant electrodes only
    - 'diff': Difference between conditions or stimulus types
    - 'zscore': Z-scored power data
    
    Parameters
    ----------
    bids_root : str
        Path to the BIDS root directory.
    recon_dir : str
        Path to the FreeSurfer reconstruction directory.
    data_type : DataType
        Type of data to load: 'power', 'sig', 'diff', or 'zscore'.
    diff_type : DiffType, optional
        For 'diff' data_type, specify 'condition', 'stimType', or 'neighborhoodNonword'.
        Required if data_type is 'diff'.
    subjects : List[str], optional
        List of subject IDs to load. If None, loads all available subjects.
    excluded_subj : List[str], optional
        List of subject IDs to exclude from loading. Applied after subject
        discovery/specification. Default is None (no exclusions).
    phases : List[Phase], optional
        List of phases to load. If None, loads all phases.
    conditions : List[Condition], optional
        List of conditions to load. If None, loads all conditions.
    band : str, optional
        Frequency band to load. Default is 'highgamma'.
    reference : str, optional
        Reference scheme. Default is 'car'.
    task : str, optional
        Task name. Default is 'LexicalNoDelay'.
        
    Attributes
    ----------
    data : Dict
        Nested dictionary storing HGAData or HGADiffData objects.
        Structure depends on data_type:
        - 'power'/'sig': data[phase][condition] -> HGAData
        - 'diff' (condition): data[phase][direction] -> HGADiffData
        - 'diff' (stimType/neighborhoodNonword): data[phase][condition][direction] -> HGADiffData
    
    Examples
    --------
    # Load significant electrodes for all conditions/phases
    >>> plotter = HGA_Plotter(
    ...     bids_root='/path/to/bids',
    ...     recon_dir='/path/to/recon',
    ...     data_type='sig'
    ... )
    
    # Load difference data for stimulus type contrasts
    >>> plotter = HGA_Plotter(
    ...     bids_root='/path/to/bids',
    ...     recon_dir='/path/to/recon',
    ...     data_type='diff',
    ...     diff_type='stimType',
    ...     phases=['Stimulus', 'Response'],
    ...     conditions=['Decision']
    ... )
    """
    
    # Class-level constants
    ALL_PHASES: List[Phase] = ['baseline', 'Cue', 'Stimulus', 'UP', 'Delay', 'Response']
    ALL_CONDITIONS: List[Condition] = ['Decision', 'Passive', 'Repeat']
    
    # Direction mappings for diff type
    CONDITION_DIRECTIONS = {
        'DecRep': ('Decision', 'Repeat'),   # Decision > Repeat
        'RepDec': ('Repeat', 'Decision'),   # Repeat > Decision
    }
    STIMTYPE_DIRECTIONS = {
        'NwWd': ('Nonword', 'Word'),         # Nonword > Word
        'WdNw': ('Word', 'Nonword'),         # Word > Nonword
    }
    NEIGHBORHOOD_DIRECTIONS = {
        'HdLd': ('High', 'Low'),             # High Density > Low Density
        'LdHd': ('Low', 'High'),             # Low Density > High Density
    }
    NEIGHBORHOOD_NONWORD_DIRECTIONS = {
        'HdLd': ('High', 'Low'),             # High Density > Low Density
        'LdHd': ('Low', 'High'),             # Low Density > High Density
    }
    
    def __init__(
        self,
        bids_root: str,
        data_type: DataType,
        recon_dir: Optional[str] = None,
        diff_type: Optional[DiffType] = None,
        subjects: Optional[List[str]] = None,
        excluded_subj: Optional[List[str]] = None,
        phases: Optional[List[Phase]] = None,
        conditions: Optional[List[Condition]] = None,
        band: str = 'highgamma',
        reference: str = 'car',
        task: str = 'LexicalNoDelay',
        use_correct: bool = False,
    ):
        # Initialize base class (sets band, reference, task, parcellation_root, recon_dir)
        super().__init__(
            band=band,
            reference=reference,
            task=task,
            parcellation_root=os.path.join(bids_root, 'derivatives/parcellation'),
            recon_dir=recon_dir,
        )

        # Store additional configuration
        self.bids_root = bids_root
        self.data_type = data_type
        self.diff_type = diff_type
        self.use_correct = use_correct
        self.excluded_subj = set(excluded_subj) if excluded_subj else set()
        
        # Validate inputs
        self._validate_inputs()
        
        # Set up paths
        self.derivatives_root = os.path.join(bids_root, f'derivatives/epoch({reference})')
        self.statistics_root = os.path.join(bids_root, 'derivatives/statistics')
        
        # Discover available subjects if not specified
        self.subjects = subjects if subjects else self._discover_subjects()
        
        # Remove excluded subjects
        if self.excluded_subj:
            self.subjects = [s for s in self.subjects if s not in self.excluded_subj]
        
        # Set phases and conditions
        self.phases = phases if phases else self._get_default_phases()
        self.conditions = conditions if conditions else self.ALL_CONDITIONS.copy()
        
        # Initialize data storage
        self.data: Dict = {}
        
        # Initialize statistics storage
        self.stats: HGAStats = HGAStats()
        
        # Load data
        self._load_data()
        
        # Load significance masks from statistics
        self._load_significance_masks()

        # Build a stable ROI -> color mapping from the loaded data so that the
        # same ROI is drawn with the same color across every figure.
        self.roi_colors: Dict[str, tuple] = self._build_roi_colors()

    def _validate_inputs(self):
        """Validate initialization parameters."""
        if self.data_type not in ['power', 'sig', 'diff', 'zscore']:
            raise ValueError(f"data_type must be 'power', 'sig', 'diff', or 'zscore', got {self.data_type}")
        
        if self.data_type == 'diff' and self.diff_type is None:
            raise ValueError("diff_type must be specified when data_type is 'diff'")
        
        if self.diff_type is not None and self.diff_type not in ['condition', 'stimType', 'neighborhood', 'neighborhoodNonword']:
            raise ValueError(f"diff_type must be 'condition', 'stimType', 'neighborhood', or 'neighborhoodNonword', got {self.diff_type}")
    
    def _discover_subjects(self) -> List[str]:
        """Discover all available subjects in the derivatives directory."""
        subjects = []
        if os.path.exists(self.derivatives_root):
            for item in os.listdir(self.derivatives_root):
                if item.startswith('sub-'):
                    subjects.append(item.replace('sub-', ''))
        return sorted(subjects)
    
    def _get_default_phases(self) -> List[Phase]:
        """Get default phases based on data type."""
        # By default, don't include baseline for plotting
        return ['Cue', 'Stimulus', 'UP', 'Delay', 'Response']
    
    def _get_datatype_folder(self) -> str:
        """Get the datatype folder name based on data_type."""
        if self.data_type == 'power':
            return 'epoch(band)(power)'
        elif self.data_type == 'sig':
            return 'epoch(band)(sig)'
        elif self.data_type == 'diff':
            return 'epoch(band)(diff)'
        elif self.data_type == 'zscore':
            return 'epoch(band)(zscore)'
        else:
            raise ValueError(f"Unknown data_type: {self.data_type}")
    
    def _get_electrode_metadata(
        self, 
        channel_names: List[str]
    ) -> ElectrodeMetadata:
        """
        Get electrode metadata including positions and ROI labels from parcellation.
        
        Parameters
        ----------
        channel_names : List[str]
            List of channel names in format 'subject_channel'.
            
        Returns
        -------
        ElectrodeMetadata
            Metadata object with positions, ROIs, etc.
        """
        # Extract subjects from channel names
        subjects = [ch.split('_', 1)[0] for ch in channel_names]
        
        # Get positions and ROI labels from parcellation
        positions = []
        rois = []
        hemis = []
        parc_cache = {}
        
        for ch in channel_names:
            subject, ch_name = ch.split('_', 1)
            
            # Cache parcellation data
            if subject not in parc_cache:
                parc_cache[subject] = self._load_parcellation(subject)
            
            parc_df = parc_cache[subject]
            if parc_df is not None:
                # The parcellation 'name' column includes subject prefix (e.g., 'D0024_LOF1')
                # So we look for either the full channel name or with subject prefix
                row = parc_df[parc_df['name'] == ch]
                if row.empty:
                    # Try with subject_channel format
                    row = parc_df[parc_df['name'] == ch_name]
                
                if not row.empty:
                    # Get position (x, y, z) - already in meters
                    pos = row[['x', 'y', 'z']].values[0]
                    positions.append(pos)
                    rois.append(row['roi'].values[0])
                    hemis.append(row['hemi'].values[0])
                else:
                    positions.append([np.nan, np.nan, np.nan])
                    rois.append(None)
                    hemis.append(None)
            else:
                positions.append([np.nan, np.nan, np.nan])
                rois.append(None)
                hemis.append(None)
        
        # Convert positions to numpy array
        positions = np.array(positions)
        
        # Check if all positions are valid
        if np.all(np.isnan(positions)):
            positions = None
        
        # Compute fsaverage positions if recon_dir is available
        positions_fsaverage = self._compute_fsaverage_positions(channel_names, positions)
        
        return ElectrodeMetadata(
            names=channel_names,
            positions=positions,
            positions_fsaverage=positions_fsaverage,
            rois=rois,
            hemis=hemis,
            subjects=subjects
        )
    
    def _filter_correct_epochs(self, epoch):
        """Filter epochs by removing trials with 'RESP_ERR' or 'LATE_RESP' in resp_annotation.
        
        Parameters
        ----------
        epoch : mne.Epochs
            The loaded epochs object. Its metadata must contain a
            'resp_annotation' column whose elements are lists of strings.
        
        Returns
        -------
        mne.Epochs
            Filtered epochs with error trials removed.
        """
        if not self.use_correct:
            return epoch
        
        if epoch.metadata is None or 'resp_annotation' not in epoch.metadata.columns:
            warnings.warn("use_correct=True but epoch metadata has no 'resp_annotation' column. Skipping filter.")
            return epoch
        
        _ERROR_TAGS = {'RESP_ERR', 'LATE_RESP'}
        
        keep_mask = epoch.metadata['resp_annotation'].apply(
            lambda x: (
                not _ERROR_TAGS.intersection(x)
                if isinstance(x, (list, tuple, set))
                else True  # keep trials with unexpected annotation format
            )
        )
        
        if keep_mask.sum() == 0:
            warnings.warn("No trials left after removing RESP_ERR/LATE_RESP trials. Returning empty epochs.")
        
        return epoch[keep_mask.values]

    def _load_data(self):
        """Load data based on data_type."""
        if self.data_type in ['power', 'sig', 'zscore']:
            self._load_power_or_sig_data()
        elif self.data_type == 'diff':
            self._load_diff_data()
    
    def _load_power_or_sig_data(self):
        """Load power or significant electrode data."""
        datatype_folder = self._get_datatype_folder()
        
        for phase in tqdm(self.phases, desc=f'Loading {self.data_type} data'):
            self.data[phase] = {}
            
            for condition in self.conditions:
                # Collect data across subjects
                all_data = []
                all_ch_names = []
                times = None
                sfreq = None
                
                for subject in self.subjects:
                    # Build BIDS path
                    bids_path = BIDSPath(
                        root=self.derivatives_root,
                        subject=subject,
                        datatype=datatype_folder,
                        task=self.task,
                        processing=phase,
                        description=condition,
                        suffix=self.band,
                        check=False
                    )
                    
                    # Try to find matching file
                    matches = bids_path.match()
                    if not matches:
                        continue
                    
                    try:
                        epoch = mne.read_epochs(matches[0].fpath, verbose=False)
                        
                        # Filter for correct trials if requested
                        epoch = self._filter_correct_epochs(epoch)
                        if len(epoch) == 0:
                            continue
                        
                        # Average across trials
                        data_mean = np.nanmean(epoch._data, axis=0)  # (n_ch, n_times)
                        
                        # Store times and sfreq from first successful load
                        if times is None:
                            times = epoch.times
                            sfreq = epoch.info['sfreq']
                        
                        # Prefix channel names with subject if not already prefixed
                        ch_names_with_subject = []
                        for ch in epoch.ch_names:
                            if ch.startswith(f"{subject}_"):
                                ch_names_with_subject.append(ch)
                            else:
                                ch_names_with_subject.append(f"{subject}_{ch}")
                        
                        all_data.append(data_mean)
                        all_ch_names.extend(ch_names_with_subject)
                        
                    except Exception as e:
                        warnings.warn(f"Could not load {subject}/{phase}/{condition}: {e}")
                        continue
                
                # Concatenate across subjects
                if all_data:
                    concatenated_data = np.concatenate(all_data, axis=0)
                    metadata = self._get_electrode_metadata(all_ch_names)
                    
                    self.data[phase][condition] = HGAData(
                        data=concatenated_data,
                        times=times,
                        sfreq=sfreq,
                        metadata=metadata
                    )
                    
                    # Update statistics
                    self.stats.update_global(concatenated_data)
                    self.stats.update_by_key(phase, concatenated_data, self.stats.by_phase)
                    self.stats.update_by_key(condition, concatenated_data, self.stats.by_condition)
                    self.stats.update_by_key((phase, condition), concatenated_data, self.stats.by_phase_condition)
    
    def _load_diff_data(self):
        """Load difference data."""
        datatype_folder = self._get_datatype_folder()
        
        if self.diff_type == 'condition':
            self._load_condition_diff_data(datatype_folder)
        elif self.diff_type == 'stimType':
            self._load_stimtype_diff_data(datatype_folder)
        elif self.diff_type == 'neighborhood':
            self._load_neighborhood_diff_data(datatype_folder)
        elif self.diff_type == 'neighborhoodNonword':
            self._load_neighborhood_nonword_diff_data(datatype_folder)
    
    def _load_condition_diff_data(self, datatype_folder: str):
        """
        Load condition difference data (e.g., Decision vs Repeat).
        
        For condition diff, there's no condition dimension - just phase and direction.
        Stores both individual group data (act/bsl) and their difference.
        """
        directions = list(self.CONDITION_DIRECTIONS.keys())
        
        for phase in tqdm(self.phases, desc='Loading condition diff data'):
            self.data[phase] = {}
            
            for direction in directions:
                # For condition diff, we need to find files with this direction
                # and aggregate the data (direction determines which trials are shown)
                greater_cond, lesser_cond = self.CONDITION_DIRECTIONS[direction]
                
                # Collect data for greater condition trials on diff-selected electrodes
                all_data_act = []   # Active/greater group
                all_data_bsl = []   # Baseline/lesser group
                all_data_diff = []  # Difference (act - bsl)
                all_ch_names = []
                times = None
                sfreq = None
                
                for subject in self.subjects:
                    # Build BIDS path for greater condition trials
                    # space-DecRepDecision means: electrodes from DecRep direction, showing Decision trials
                    space_label = f"{direction}{greater_cond}"
                    
                    bids_path = BIDSPath(
                        root=self.derivatives_root,
                        subject=subject,
                        datatype=datatype_folder,
                        task=self.task,
                        processing=phase,
                        space=space_label,
                        recording='condition',
                        description=greater_cond,
                        suffix=self.band,
                        check=False
                    )
                    
                    matches = bids_path.match()
                    if not matches:
                        continue
                    
                    try:
                        epoch_greater = mne.read_epochs(matches[0].fpath, verbose=False)
                        epoch_greater = self._filter_correct_epochs(epoch_greater)
                        if len(epoch_greater) == 0:
                            continue
                        
                        # Load lesser condition for the same electrodes
                        space_label_lesser = f"{direction}{lesser_cond}"
                        bids_path_lesser = bids_path.copy().update(
                            space=space_label_lesser,
                            description=lesser_cond
                        )
                        matches_lesser = bids_path_lesser.match()
                        
                        if not matches_lesser:
                            continue
                        
                        epoch_lesser = mne.read_epochs(matches_lesser[0].fpath, verbose=False)
                        epoch_lesser = self._filter_correct_epochs(epoch_lesser)
                        if len(epoch_lesser) == 0:
                            continue
                        
                        # Compute group means and difference
                        data_greater = np.nanmean(epoch_greater._data, axis=0)
                        data_lesser = np.nanmean(epoch_lesser._data, axis=0)
                        data_diff = data_greater - data_lesser
                        
                        if times is None:
                            times = epoch_greater.times
                            sfreq = epoch_greater.info['sfreq']
                        
                        # Prefix channel names with subject if not already prefixed
                        ch_names_with_subject = []
                        for ch in epoch_greater.ch_names:
                            if ch.startswith(f"{subject}_"):
                                ch_names_with_subject.append(ch)
                            else:
                                ch_names_with_subject.append(f"{subject}_{ch}")
                        
                        all_data_act.append(data_greater)
                        all_data_bsl.append(data_lesser)
                        all_data_diff.append(data_diff)
                        all_ch_names.extend(ch_names_with_subject)
                        
                    except Exception as e:
                        warnings.warn(f"Could not load {subject}/{phase}/{direction}: {e}")
                        continue
                
                if all_data_diff:
                    concatenated_data_act = np.concatenate(all_data_act, axis=0)
                    concatenated_data_bsl = np.concatenate(all_data_bsl, axis=0)
                    concatenated_data_diff = np.concatenate(all_data_diff, axis=0)
                    metadata = self._get_electrode_metadata(all_ch_names)
                    
                    self.data[phase][direction] = HGADiffData(
                        data=concatenated_data_diff,
                        data_act=concatenated_data_act,
                        data_bsl=concatenated_data_bsl,
                        times=times,
                        sfreq=sfreq,
                        metadata=metadata,
                        direction=direction,
                        diff_type='condition',
                        condition=None
                    )
                    
                    # Update statistics (use diff data for statistics)
                    self.stats.update_global(concatenated_data_diff)
                    self.stats.update_by_key(phase, concatenated_data_diff, self.stats.by_phase)
                    self.stats.update_by_key(direction, concatenated_data_diff, self.stats.by_direction)
                    self.stats.update_by_key((phase, direction), concatenated_data_diff, self.stats.by_phase_direction)
    
    def _load_stimtype_diff_data(self, datatype_folder: str):
        """
        Load stimulus type difference data (e.g., Word vs Nonword).
        
        For stimType diff, we have phase, condition, and direction dimensions.
        Stores both individual group data (act/bsl) and their difference.
        """
        directions = list(self.STIMTYPE_DIRECTIONS.keys())
        
        for phase in tqdm(self.phases, desc='Loading stimType diff data'):
            self.data[phase] = {}
            
            for condition in self.conditions:
                self.data[phase][condition] = {}
                
                for direction in directions:
                    greater_stim, lesser_stim = self.STIMTYPE_DIRECTIONS[direction]
                    
                    all_data_act = []   # Active/greater group
                    all_data_bsl = []   # Baseline/lesser group
                    all_data_diff = []  # Difference (act - bsl)
                    all_ch_names = []
                    times = None
                    sfreq = None
                    
                    for subject in self.subjects:
                        # space-NwWdNonword means: electrodes from NwWd direction, showing Nonword trials
                        space_label = f"{direction}{greater_stim}"
                        
                        bids_path = BIDSPath(
                            root=self.derivatives_root,
                            subject=subject,
                            datatype=datatype_folder,
                            task=self.task,
                            processing=phase,
                            space=space_label,
                            recording='stimType',
                            description=condition,
                            suffix=self.band,
                            check=False
                        )
                        
                        matches = bids_path.match()
                        if not matches:
                            continue
                        
                        try:
                            epoch_greater = mne.read_epochs(matches[0].fpath, verbose=False)
                            epoch_greater = self._filter_correct_epochs(epoch_greater)
                            if len(epoch_greater) == 0:
                                continue
                            
                            # Load lesser stimulus type for same electrodes
                            space_label_lesser = f"{direction}{lesser_stim}"
                            bids_path_lesser = bids_path.copy().update(space=space_label_lesser)
                            matches_lesser = bids_path_lesser.match()
                            
                            if not matches_lesser:
                                continue
                            
                            epoch_lesser = mne.read_epochs(matches_lesser[0].fpath, verbose=False)
                            epoch_lesser = self._filter_correct_epochs(epoch_lesser)
                            if len(epoch_lesser) == 0:
                                continue
                            
                            # Compute group means and difference
                            data_greater = np.nanmean(epoch_greater._data, axis=0)
                            data_lesser = np.nanmean(epoch_lesser._data, axis=0)
                            data_diff = data_greater - data_lesser
                            
                            if times is None:
                                times = epoch_greater.times
                                sfreq = epoch_greater.info['sfreq']
                            
                            # Prefix channel names with subject if not already prefixed
                            ch_names_with_subject = []
                            for ch in epoch_greater.ch_names:
                                if ch.startswith(f"{subject}_"):
                                    ch_names_with_subject.append(ch)
                                else:
                                    ch_names_with_subject.append(f"{subject}_{ch}")
                            
                            all_data_act.append(data_greater)
                            all_data_bsl.append(data_lesser)
                            all_data_diff.append(data_diff)
                            all_ch_names.extend(ch_names_with_subject)
                            
                        except Exception as e:
                            warnings.warn(f"Could not load {subject}/{phase}/{condition}/{direction}: {e}")
                            continue
                    
                    if all_data_diff:
                        concatenated_data_act = np.concatenate(all_data_act, axis=0)
                        concatenated_data_bsl = np.concatenate(all_data_bsl, axis=0)
                        concatenated_data_diff = np.concatenate(all_data_diff, axis=0)
                        metadata = self._get_electrode_metadata(all_ch_names)
                        
                        self.data[phase][condition][direction] = HGADiffData(
                            data=concatenated_data_diff,
                            data_act=concatenated_data_act,
                            data_bsl=concatenated_data_bsl,
                            times=times,
                            sfreq=sfreq,
                            metadata=metadata,
                            direction=direction,
                            diff_type='stimType',
                            condition=condition
                        )
                        
                        # Update statistics (use diff data for statistics)
                        self.stats.update_global(concatenated_data_diff)
                        self.stats.update_by_key(phase, concatenated_data_diff, self.stats.by_phase)
                        self.stats.update_by_key(condition, concatenated_data_diff, self.stats.by_condition)
                        self.stats.update_by_key(direction, concatenated_data_diff, self.stats.by_direction)
                        self.stats.update_by_key((phase, condition), concatenated_data_diff, self.stats.by_phase_condition)
                        self.stats.update_by_key((phase, direction), concatenated_data_diff, self.stats.by_phase_direction)
                        self.stats.update_by_key((phase, condition, direction), concatenated_data_diff, self.stats.by_phase_condition_direction)
    
    def _load_neighborhood_diff_data(self, datatype_folder: str):
        """
        Load neighborhood density difference data (all stimuli).
        
        For neighborhood diff, we have phase, condition, and direction dimensions.
        - Directions: 'HdLd' (High > Low density), 'LdHd' (Low > High density)
        - Groups: 'High' and 'Low' neighborhood density
        
        Stores both individual group data (act/bsl) and their difference.
        """
        directions = list(self.NEIGHBORHOOD_DIRECTIONS.keys())
        
        for phase in tqdm(self.phases, desc='Loading neighborhood diff data'):
            self.data[phase] = {}
            
            for condition in self.conditions:
                self.data[phase][condition] = {}
                
                for direction in directions:
                    greater_group, lesser_group = self.NEIGHBORHOOD_DIRECTIONS[direction]
                    
                    all_data_act = []   # Active/greater group (e.g., High for HdLd)
                    all_data_bsl = []   # Baseline/lesser group (e.g., Low for HdLd)
                    all_data_diff = []  # Difference (act - bsl)
                    all_ch_names = []
                    times = None
                    sfreq = None
                    
                    for subject in self.subjects:
                        # space-HdLdHigh means: electrodes from HdLd direction, showing High density trials
                        space_label = f"{direction}{greater_group}"
                        
                        bids_path = BIDSPath(
                            root=self.derivatives_root,
                            subject=subject,
                            datatype=datatype_folder,
                            task=self.task,
                            processing=phase,
                            space=space_label,
                            recording='neighborhood',
                            description=condition,
                            suffix=self.band,
                            check=False
                        )
                        
                        matches = bids_path.match()
                        if not matches:
                            continue
                        
                        try:
                            epoch_greater = mne.read_epochs(matches[0].fpath, verbose=False)
                            epoch_greater = self._filter_correct_epochs(epoch_greater)
                            if len(epoch_greater) == 0:
                                continue
                            
                            # Load lesser group for same electrodes
                            space_label_lesser = f"{direction}{lesser_group}"
                            bids_path_lesser = bids_path.copy().update(space=space_label_lesser)
                            matches_lesser = bids_path_lesser.match()
                            
                            if not matches_lesser:
                                continue
                            
                            epoch_lesser = mne.read_epochs(matches_lesser[0].fpath, verbose=False)
                            epoch_lesser = self._filter_correct_epochs(epoch_lesser)
                            if len(epoch_lesser) == 0:
                                continue
                            
                            # Compute group means and difference
                            data_greater = np.nanmean(epoch_greater._data, axis=0)
                            data_lesser = np.nanmean(epoch_lesser._data, axis=0)
                            data_diff = data_greater - data_lesser
                            
                            if times is None:
                                times = epoch_greater.times
                                sfreq = epoch_greater.info['sfreq']
                            
                            # Prefix channel names with subject if not already prefixed
                            ch_names_with_subject = []
                            for ch in epoch_greater.ch_names:
                                if ch.startswith(f"{subject}_"):
                                    ch_names_with_subject.append(ch)
                                else:
                                    ch_names_with_subject.append(f"{subject}_{ch}")
                            
                            all_data_act.append(data_greater)
                            all_data_bsl.append(data_lesser)
                            all_data_diff.append(data_diff)
                            all_ch_names.extend(ch_names_with_subject)
                            
                        except Exception as e:
                            warnings.warn(f"Could not load {subject}/{phase}/{condition}/{direction}: {e}")
                            continue
                    
                    if all_data_diff:
                        concatenated_data_act = np.concatenate(all_data_act, axis=0)
                        concatenated_data_bsl = np.concatenate(all_data_bsl, axis=0)
                        concatenated_data_diff = np.concatenate(all_data_diff, axis=0)
                        metadata = self._get_electrode_metadata(all_ch_names)
                        
                        self.data[phase][condition][direction] = HGADiffData(
                            data=concatenated_data_diff,
                            data_act=concatenated_data_act,
                            data_bsl=concatenated_data_bsl,
                            times=times,
                            sfreq=sfreq,
                            metadata=metadata,
                            direction=direction,
                            diff_type='neighborhood',
                            condition=condition
                        )
                        
                        # Update statistics (use diff data for statistics)
                        self.stats.update_global(concatenated_data_diff)
                        self.stats.update_by_key(phase, concatenated_data_diff, self.stats.by_phase)
                        self.stats.update_by_key(condition, concatenated_data_diff, self.stats.by_condition)
                        self.stats.update_by_key(direction, concatenated_data_diff, self.stats.by_direction)
                        self.stats.update_by_key((phase, condition), concatenated_data_diff, self.stats.by_phase_condition)
                        self.stats.update_by_key((phase, direction), concatenated_data_diff, self.stats.by_phase_direction)
                        self.stats.update_by_key((phase, condition, direction), concatenated_data_diff, self.stats.by_phase_condition_direction)
    
    def _load_neighborhood_nonword_diff_data(self, datatype_folder: str):
        """
        Load neighborhood density difference data for Nonword stimuli.
        
        For neighborhoodNonword diff, we have phase, condition, and direction dimensions.
        - Directions: 'HdLd' (High > Low density), 'LdHd' (Low > High density)
        - Groups: 'High' and 'Low' neighborhood density
        - Condition: typically 'Repeat' only (as Nonword appears only in Repeat task)
        
        Stores both individual group data (act/bsl) and their difference.
        """
        directions = list(self.NEIGHBORHOOD_NONWORD_DIRECTIONS.keys())
        
        for phase in tqdm(self.phases, desc='Loading neighborhoodNonword diff data'):
            self.data[phase] = {}
            
            for condition in self.conditions:
                self.data[phase][condition] = {}
                
                for direction in directions:
                    greater_group, lesser_group = self.NEIGHBORHOOD_NONWORD_DIRECTIONS[direction]
                    
                    all_data_act = []   # Active/greater group (e.g., High for HdLd)
                    all_data_bsl = []   # Baseline/lesser group (e.g., Low for HdLd)
                    all_data_diff = []  # Difference (act - bsl)
                    all_ch_names = []
                    times = None
                    sfreq = None
                    
                    for subject in self.subjects:
                        # space-HdLdHigh means: electrodes from HdLd direction, showing High density trials
                        space_label = f"{direction}{greater_group}"
                        
                        bids_path = BIDSPath(
                            root=self.derivatives_root,
                            subject=subject,
                            datatype=datatype_folder,
                            task=self.task,
                            processing=phase,
                            space=space_label,
                            recording='neighborhoodNonword',
                            description=condition,
                            suffix=self.band,
                            check=False
                        )
                        
                        matches = bids_path.match()
                        if not matches:
                            continue
                        
                        try:
                            epoch_greater = mne.read_epochs(matches[0].fpath, verbose=False)
                            epoch_greater = self._filter_correct_epochs(epoch_greater)
                            if len(epoch_greater) == 0:
                                continue
                            
                            # Load lesser group for same electrodes
                            space_label_lesser = f"{direction}{lesser_group}"
                            bids_path_lesser = bids_path.copy().update(space=space_label_lesser)
                            matches_lesser = bids_path_lesser.match()
                            
                            if not matches_lesser:
                                continue
                            
                            epoch_lesser = mne.read_epochs(matches_lesser[0].fpath, verbose=False)
                            epoch_lesser = self._filter_correct_epochs(epoch_lesser)
                            if len(epoch_lesser) == 0:
                                continue
                            
                            # Compute group means and difference
                            data_greater = np.nanmean(epoch_greater._data, axis=0)
                            data_lesser = np.nanmean(epoch_lesser._data, axis=0)
                            data_diff = data_greater - data_lesser
                            
                            if times is None:
                                times = epoch_greater.times
                                sfreq = epoch_greater.info['sfreq']
                            
                            # Prefix channel names with subject if not already prefixed
                            ch_names_with_subject = []
                            for ch in epoch_greater.ch_names:
                                if ch.startswith(f"{subject}_"):
                                    ch_names_with_subject.append(ch)
                                else:
                                    ch_names_with_subject.append(f"{subject}_{ch}")
                            
                            all_data_act.append(data_greater)
                            all_data_bsl.append(data_lesser)
                            all_data_diff.append(data_diff)
                            all_ch_names.extend(ch_names_with_subject)
                            
                        except Exception as e:
                            warnings.warn(f"Could not load {subject}/{phase}/{condition}/{direction}: {e}")
                            continue
                    
                    if all_data_diff:
                        concatenated_data_act = np.concatenate(all_data_act, axis=0)
                        concatenated_data_bsl = np.concatenate(all_data_bsl, axis=0)
                        concatenated_data_diff = np.concatenate(all_data_diff, axis=0)
                        metadata = self._get_electrode_metadata(all_ch_names)
                        
                        self.data[phase][condition][direction] = HGADiffData(
                            data=concatenated_data_diff,
                            data_act=concatenated_data_act,
                            data_bsl=concatenated_data_bsl,
                            times=times,
                            sfreq=sfreq,
                            metadata=metadata,
                            direction=direction,
                            diff_type='neighborhoodNonword',
                            condition=condition
                        )
                        
                        # Update statistics (use diff data for statistics)
                        self.stats.update_global(concatenated_data_diff)
                        self.stats.update_by_key(phase, concatenated_data_diff, self.stats.by_phase)
                        self.stats.update_by_key(condition, concatenated_data_diff, self.stats.by_condition)
                        self.stats.update_by_key(direction, concatenated_data_diff, self.stats.by_direction)
                        self.stats.update_by_key((phase, condition), concatenated_data_diff, self.stats.by_phase_condition)
                        self.stats.update_by_key((phase, direction), concatenated_data_diff, self.stats.by_phase_direction)
                        self.stats.update_by_key((phase, condition, direction), concatenated_data_diff, self.stats.by_phase_condition_direction)
    
    # =========================================================================
    # Significance mask loading
    # =========================================================================
    def _load_significance_masks(self):
        """
        Load significance masks from statistics H5 files and attach to data objects.
        
        For each loaded HGAData/HGADiffData object, finds the corresponding
        statistics H5 file for each subject, reads the mask, aligns channels
        with the current data, and stores the combined mask.
        
        Statistics file locations:
        - Non-diff: derivatives/statistics/sub-{subject}/{reference}/
                    sub-{subject}_task-{task}_proc-{phase}_desc-{condition}_{band}.h5
        - Diff (condition): derivatives/statistics/sub-{subject}/{reference}(diff)/
                    sub-{subject}_task-{task}_proc-{phase}_space-{direction}_rec-condition_{band}.h5
        - Diff (stimType): derivatives/statistics/sub-{subject}/{reference}(diff)/
                    sub-{subject}_task-{task}_proc-{phase}_space-{direction}_rec-stimType_desc-{condition}_{band}.h5
        - Diff (neighborhoodNonword): derivatives/statistics/sub-{subject}/{reference}(diff)/
                    sub-{subject}_task-{task}_proc-{phase}_space-{direction}_rec-neighborhoodNonword_desc-{condition}_{band}.h5
        """
        if not os.path.exists(self.statistics_root):
            warnings.warn(f"Statistics directory not found: {self.statistics_root}. Masks not loaded.")
            return
        
        if self.data_type in ['power', 'sig', 'zscore']:
            self._load_masks_power_or_sig()
        elif self.data_type == 'diff':
            self._load_masks_diff()
    
    def _load_masks_power_or_sig(self):
        """Load significance masks for power/sig/zscore data."""
        for phase in self.data:
            for condition in self.data[phase]:
                data_obj = self.data[phase][condition]
                if data_obj is None:
                    continue
                mask = self._build_mask_for_data(
                    data_obj=data_obj,
                    phase=phase,
                    condition=condition,
                    direction=None,
                    diff_type=None,
                )
                data_obj.mask = mask
    
    def _load_masks_diff(self):
        """Load significance masks for diff data."""
        if self.diff_type == 'condition':
            for phase in self.data:
                for direction in self.data[phase]:
                    data_obj = self.data[phase][direction]
                    if data_obj is None:
                        continue
                    mask = self._build_mask_for_data(
                        data_obj=data_obj,
                        phase=phase,
                        condition=None,
                        direction=direction,
                        diff_type='condition',
                    )
                    data_obj.mask = mask
        
        elif self.diff_type in ['stimType', 'neighborhood', 'neighborhoodNonword']:
            for phase in self.data:
                for condition in self.data[phase]:
                    for direction in self.data[phase][condition]:
                        data_obj = self.data[phase][condition][direction]
                        if data_obj is None:
                            continue
                        mask = self._build_mask_for_data(
                            data_obj=data_obj,
                            phase=phase,
                            condition=condition,
                            direction=direction,
                            diff_type=self.diff_type,
                        )
                        data_obj.mask = mask
    
    def _build_mask_for_data(
        self,
        data_obj: Union[HGAData, HGADiffData],
        phase: str,
        condition: Optional[str],
        direction: Optional[str],
        diff_type: Optional[str],
    ) -> Optional[np.ndarray]:
        """
        Build a significance mask aligned with the electrodes in data_obj.
        
        Iterates over subjects present in data_obj, loads the corresponding
        statistics H5 file, extracts the mask rows for channels that appear
        in the data, and concatenates them in the same electrode order.
        
        Parameters
        ----------
        data_obj : HGAData or HGADiffData
            The data object to build a mask for.
        phase : str
            Phase name.
        condition : str or None
            Condition name (for non-diff and stimType/neighborhoodNonword diff).
        direction : str or None
            Direction name (for diff data).
        diff_type : str or None
            Diff type ('condition', 'stimType', 'neighborhoodNonword') or None.
            
        Returns
        -------
        np.ndarray or None
            Boolean mask of shape (n_electrodes, n_times), or None if no mask
            could be loaded.
        """
        ch_names = data_obj.metadata.names
        n_electrodes = len(ch_names)
        n_times = data_obj.n_times
        
        # Build the combined mask (initialize as zeros = not significant)
        combined_mask = np.zeros((n_electrodes, n_times), dtype=np.int64)
        any_loaded = False
        
        # Group channels by subject for efficient file loading
        subject_channel_indices = {}  # subject -> list of (channel_name, global_index)
        for i, ch in enumerate(ch_names):
            subject = ch.split('_', 1)[0]
            if subject not in subject_channel_indices:
                subject_channel_indices[subject] = []
            subject_channel_indices[subject].append((ch, i))
        
        for subject, ch_list in subject_channel_indices.items():
            # Build the statistics file path
            h5_path = self._get_statistics_h5_path(
                subject=subject,
                phase=phase,
                condition=condition,
                direction=direction,
                diff_type=diff_type,
            )
            
            if h5_path is None or not os.path.exists(h5_path):
                continue
            
            try:
                with h5py.File(h5_path, 'r') as f:
                    # Read channel names from H5
                    h5_ch_names_raw = f['ch_names'][:]
                    h5_ch_names = [
                        name.decode('utf-8') if isinstance(name, bytes) else str(name)
                        for name in h5_ch_names_raw
                    ]
                    
                    # Read mask
                    h5_mask = f['mask'][:]  # (n_h5_electrodes, n_h5_times)
                    
                    # Build a lookup: h5 channel name -> h5 row index
                    h5_ch_to_idx = {name: idx for idx, name in enumerate(h5_ch_names)}
                    
                    # For each channel in our data that belongs to this subject,
                    # find it in the H5 and copy the mask row
                    for ch_name, global_idx in ch_list:
                        if ch_name in h5_ch_to_idx:
                            h5_idx = h5_ch_to_idx[ch_name]
                            # Handle potential time dimension mismatch
                            n_h5_times = h5_mask.shape[1]
                            n_copy = min(n_times, n_h5_times)
                            combined_mask[global_idx, :n_copy] = h5_mask[h5_idx, :n_copy]
                            any_loaded = True
                        # If channel not found in H5, leave as zeros (not significant)
                        
            except Exception as e:
                warnings.warn(
                    f"Could not load statistics mask from {h5_path}: {e}"
                )
                continue
        
        if not any_loaded:
            return None
        
        return combined_mask
    
    def _get_statistics_h5_path(
        self,
        subject: str,
        phase: str,
        condition: Optional[str],
        direction: Optional[str],
        diff_type: Optional[str],
    ) -> Optional[str]:
        """
        Construct the path to a statistics H5 file.
        
        Parameters
        ----------
        subject : str
            Subject ID (without 'sub-' prefix).
        phase : str
            Phase name.
        condition : str or None
            Condition name.
        direction : str or None
            Direction name.
        diff_type : str or None
            Diff type.
            
        Returns
        -------
        str or None
            Full path to the H5 file, or None if path cannot be constructed.
        """
        if diff_type is None:
            # Non-diff data: statistics/sub-{subject}/{reference}/
            # sub-{subject}_task-{task}_proc-{phase}_desc-{condition}_{band}.h5
            stat_dir = os.path.join(
                self.statistics_root,
                f'sub-{subject}',
                self.reference,
            )
            filename = (
                f'sub-{subject}_task-{self.task}'
                f'_proc-{phase}'
                f'_desc-{condition}'
                f'_{self.band}.h5'
            )
        else:
            # Diff data: statistics/sub-{subject}/{reference}(diff)/
            stat_dir = os.path.join(
                self.statistics_root,
                f'sub-{subject}',
                f'{self.reference}(diff)',
            )
            
            if diff_type == 'condition':
                # sub-{subject}_task-{task}_proc-{phase}_space-{direction}_rec-condition_{band}.h5
                filename = (
                    f'sub-{subject}_task-{self.task}'
                    f'_proc-{phase}'
                    f'_space-{direction}'
                    f'_rec-condition'
                    f'_{self.band}.h5'
                )
            elif diff_type in ['stimType', 'neighborhood', 'neighborhoodNonword']:
                # sub-{subject}_task-{task}_proc-{phase}_space-{direction}_rec-{diff_type}_desc-{condition}_{band}.h5
                filename = (
                    f'sub-{subject}_task-{self.task}'
                    f'_proc-{phase}'
                    f'_space-{direction}'
                    f'_rec-{diff_type}'
                    f'_desc-{condition}'
                    f'_{self.band}.h5'
                )
            else:
                return None
        
        return os.path.join(stat_dir, filename)
    
    # =========================================================================
    # Public API methods
    # =========================================================================
    def get_data(
        self, 
        phase: Phase, 
        condition: Optional[Condition] = None,
        direction: Optional[str] = None
    ) -> Union[HGAData, HGADiffData, None]:
        """
        Get data for a specific phase/condition/direction.
        
        Parameters
        ----------
        phase : Phase
            The phase to retrieve data for.
        condition : Condition, optional
            The condition to retrieve data for.
            Required for 'power', 'sig', and 'diff' with stimType.
        direction : str, optional
            The direction for diff data (e.g., 'DecRep', 'NwWd').
            Required for 'diff' data type.
            
        Returns
        -------
        HGAData or HGADiffData or None
            The requested data, or None if not available.
            
        Notes
        -----
        For 'diff' data type, returns an HGADiffData object. To access specific
        group data (act/bsl/diff), use the `get_group_data(group)` method on the
        returned object, or use the convenience method `get_diff_group_data()`.
        
        Examples
        --------
        >>> # Get HGADiffData object
        >>> diff_data = plotter.get_data(phase='Stimulus', direction='NwWd')
        >>> # Access specific group via method
        >>> act_array = diff_data.get_group_data('act')  # Nonword data
        >>> bsl_array = diff_data.get_group_data('bsl')  # Word data
        >>> diff_array = diff_data.get_group_data('diff')  # Nonword - Word
        """
        if phase not in self.data:
            return None
        
        if self.data_type in ['power', 'sig', 'zscore']:
            if condition is None:
                raise ValueError("condition is required for power/sig/zscore data")
            return self.data[phase].get(condition)
        
        elif self.data_type == 'diff':
            if direction is None:
                raise ValueError("direction is required for diff data")
            
            if self.diff_type == 'condition':
                return self.data[phase].get(direction)
            else:  # stimType or neighborhoodNonword (both have phase -> condition -> direction structure)
                if condition is None:
                    raise ValueError(f"condition is required for {self.diff_type} diff data")
                return self.data[phase].get(condition, {}).get(direction)
        
        return None
    
    def get_diff_group_data(
        self,
        phase: Phase,
        direction: str,
        diff_group: DiffDataGroup = 'diff',
        condition: Optional[Condition] = None,
    ) -> Optional[np.ndarray]:
        """
        Get specific group data from diff data type.
        
        This is a convenience method for accessing act/bsl/diff data arrays
        directly without first retrieving the HGADiffData object.
        
        Parameters
        ----------
        phase : Phase
            The phase to retrieve data for.
        direction : str
            The direction for diff data (e.g., 'DecRep', 'NwWd').
        diff_group : str
            Which group to return:
            - 'act': Active/greater group (e.g., Nonword for NwWd, Decision for DecRep)
            - 'bsl': Baseline/lesser group (e.g., Word for NwWd, Repeat for DecRep)
            - 'diff': Difference data (act - bsl), default
        condition : Condition, optional
            Required for stimType diff data.
            
        Returns
        -------
        np.ndarray or None
            Data array of shape (n_electrodes, n_times), or None if not available.
            
        Raises
        ------
        ValueError
            If data_type is not 'diff' or if diff_group is invalid.
            
        Examples
        --------
        >>> # Get Nonword group data for NwWd direction
        >>> nonword_data = plotter.get_diff_group_data(
        ...     phase='Stimulus', direction='NwWd', diff_group='act'
        ... )
        >>> # Get Word group data
        >>> word_data = plotter.get_diff_group_data(
        ...     phase='Stimulus', direction='NwWd', diff_group='bsl'
        ... )
        >>> # Get difference (Nonword - Word)
        >>> diff_data = plotter.get_diff_group_data(
        ...     phase='Stimulus', direction='NwWd', diff_group='diff'
        ... )
        """
        if self.data_type != 'diff':
            raise ValueError(f"get_diff_group_data() is only for 'diff' data type, got '{self.data_type}'")
        
        if diff_group not in ['act', 'bsl', 'diff']:
            raise ValueError(f"diff_group must be 'act', 'bsl', or 'diff', got '{diff_group}'")
        
        data_obj = self.get_data(phase, condition, direction)
        if data_obj is None:
            return None
        
        return data_obj.get_group_data(diff_group)
    
    def get_mask(
        self,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Get significance mask for a specific phase/condition/direction.
        
        Returns the mask loaded from per-subject statistics H5 files,
        aligned with the electrodes in the corresponding data object.
        
        Parameters
        ----------
        phase : Phase
            The phase to retrieve the mask for.
        condition : Condition, optional
            The condition to retrieve the mask for.
            Required for 'power', 'sig', 'zscore', and 'diff' with stimType/neighborhoodNonword.
        direction : str, optional
            The direction for diff data.
            Required for 'diff' data type.
            
        Returns
        -------
        np.ndarray or None
            Boolean mask of shape (n_electrodes, n_times), where 1 indicates
            significance, or None if no mask is available.
            
        Examples
        --------
        >>> # For power/sig data
        >>> mask = plotter.get_mask(phase='Stimulus', condition='Decision')
        >>> # For diff condition data
        >>> mask = plotter.get_mask(phase='Stimulus', direction='DecRep')
        >>> # For diff stimType data
        >>> mask = plotter.get_mask(phase='Stimulus', condition='Decision', direction='NwWd')
        >>> # Apply mask to data
        >>> data = plotter.get_data(phase='Stimulus', condition='Decision')
        >>> masked_data = data.data * mask  # zero out non-significant
        """
        data_obj = self.get_data(phase, condition, direction)
        if data_obj is None:
            return None
        return data_obj.mask
    
    def get_available_keys(self) -> Dict:
        """
        Get available phases, conditions, and directions.
        
        Returns
        -------
        Dict
            Dictionary with 'phases', 'conditions', 'directions' keys.
        """
        result = {
            'phases': list(self.data.keys()),
            'conditions': [],
            'directions': []
        }
        
        if self.data_type in ['power', 'sig', 'zscore']:
            for phase in self.data:
                result['conditions'].extend(list(self.data[phase].keys()))
            result['conditions'] = list(set(result['conditions']))
        
        elif self.data_type == 'diff':
            if self.diff_type == 'condition':
                for phase in self.data:
                    result['directions'].extend(list(self.data[phase].keys()))
                result['directions'] = list(set(result['directions']))
            else:  # stimType or neighborhoodNonword
                for phase in self.data:
                    for condition in self.data[phase]:
                        result['conditions'].append(condition)
                        result['directions'].extend(list(self.data[phase][condition].keys()))
                result['conditions'] = list(set(result['conditions']))
                result['directions'] = list(set(result['directions']))
        
        return result
    
    def summary(self) -> str:
        """
        Get a summary string of the loaded data.
        
        Returns
        -------
        str
            Human-readable summary of the data.
        """
        lines = [
            f"HGA_Plotter Summary",
            f"=" * 50,
            f"Data type: {self.data_type}",
            f"Diff type: {self.diff_type}" if self.diff_type else "",
            f"Band: {self.band}",
            f"Reference: {self.reference}",
            f"Subjects loaded: {len(self.subjects)}",
            f"Phases: {self.phases}",
            f"Conditions: {self.conditions}",
            f"",
            f"Data structure:",
        ]
        
        available = self.get_available_keys()
        
        if self.data_type in ['power', 'sig', 'zscore']:
            for phase in available['phases']:
                lines.append(f"  {phase}:")
                for condition in available['conditions']:
                    data = self.get_data(phase, condition)
                    if data:
                        lines.append(f"    {condition}: {data.n_electrodes} electrodes, {data.n_times} timepoints")
        
        elif self.data_type == 'diff':
            if self.diff_type == 'condition':
                for phase in available['phases']:
                    lines.append(f"  {phase}:")
                    for direction in available['directions']:
                        data = self.get_data(phase, direction=direction)
                        if data:
                            lines.append(f"    {direction}: {data.n_electrodes} electrodes, {data.n_times} timepoints")
            else:  # stimType or neighborhoodNonword
                for phase in available['phases']:
                    lines.append(f"  {phase}:")
                    for condition in available['conditions']:
                        for direction in available['directions']:
                            data = self.get_data(phase, condition, direction)
                            if data:
                                lines.append(f"    {condition}/{direction}: {data.n_electrodes} electrodes, {data.n_times} timepoints")
        
        return '\n'.join(lines)
    
    def __repr__(self) -> str:
        return f"HGA_Plotter(data_type='{self.data_type}', n_subjects={len(self.subjects)}, phases={self.phases})"
    
    # =========================================================================
    # Statistics accessor methods
    # =========================================================================
    def get_stats(
        self,
        phase: Optional[Phase] = None,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
    ) -> Tuple[float, float]:
        """
        Get HGA min/max statistics for specified criteria.
        
        This is a convenience method that automatically determines the appropriate
        statistics level based on the provided parameters.
        
        Parameters
        ----------
        phase : Phase, optional
            Phase to get statistics for.
        condition : Condition, optional
            Condition to get statistics for.
        direction : str, optional
            Direction to get statistics for (for diff data).
            
        Returns
        -------
        Tuple[float, float]
            (min, max) tuple for the specified criteria.
            
        Examples
        --------
        >>> plotter.get_stats()  # Global min/max
        >>> plotter.get_stats(phase='Stimulus')  # Min/max for Stimulus phase
        >>> plotter.get_stats(condition='Decision')  # Min/max for Decision condition
        >>> plotter.get_stats(phase='Stimulus', condition='Decision')  # Min/max for specific combination
        >>> plotter.get_stats(phase='Stimulus', direction='DecRep')  # For diff data
        """
        # No parameters: return global
        if phase is None and condition is None and direction is None:
            return self.stats.get_global()
        
        # All three specified (stimType diff)
        if phase is not None and condition is not None and direction is not None:
            result = self.stats.get_by_phase_condition_direction(phase, condition, direction)
            if result is not None:
                return result
        
        # Phase + direction (condition diff)
        if phase is not None and direction is not None and condition is None:
            result = self.stats.get_by_phase_direction(phase, direction)
            if result is not None:
                return result
        
        # Phase + condition
        if phase is not None and condition is not None and direction is None:
            result = self.stats.get_by_phase_condition(phase, condition)
            if result is not None:
                return result
        
        # Only phase
        if phase is not None and condition is None and direction is None:
            result = self.stats.get_by_phase(phase)
            if result is not None:
                return result
        
        # Only condition
        if condition is not None and phase is None and direction is None:
            result = self.stats.get_by_condition(condition)
            if result is not None:
                return result
        
        # Only direction
        if direction is not None and phase is None and condition is None:
            result = self.stats.get_by_direction(direction)
            if result is not None:
                return result
        
        # Fallback to global if specific combination not found
        warnings.warn(
            f"No statistics found for phase={phase}, condition={condition}, direction={direction}. "
            f"Returning global statistics."
        )
        return self.stats.get_global()
    
    def stats_summary(self) -> str:
        """
        Get a summary string of HGA statistics.
        
        Returns
        -------
        str
            Human-readable summary of the statistics.
        """
        return self.stats.summary()
    
    def get_percentile(
        self,
        percentile: Union[float, List[float]],
        phase: Optional[Phase] = None,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        diff_group: DiffDataGroup = 'diff',
    ) -> Union[float, np.ndarray]:
        """
        Get percentile value(s) of HGA data under specified constraints.
        
        Computes the percentile(s) of data across all matching phase/condition/direction
        combinations. If a dimension is not specified, all available values for that
        dimension are included in the computation.
        
        Parameters
        ----------
        percentile : float or list of float
            Percentile(s) to compute, in range [0, 100].
        phase : Phase, optional
            Specific phase to include. If None, includes all phases.
        condition : Condition, optional
            Specific condition to include. If None, includes all conditions.
            Not used for condition-type diff data.
        direction : str, optional
            Specific direction for diff data. If None, includes all directions.
            Only used for diff data type.
        diff_group : str
            For diff data type, which group to use:
            - 'act': Active/greater group (e.g., Nonword, Decision)
            - 'bsl': Baseline/lesser group (e.g., Word, Repeat)
            - 'diff': Difference data (act - bsl), default
            Required for diff data type, ignored otherwise.
            
        Returns
        -------
        float or np.ndarray
            Percentile value(s). Returns a single float if percentile is a scalar,
            or an array if percentile is a list.
            
        Raises
        ------
        ValueError
            If data_type is 'diff' and diff_group is not specified or invalid.
            
        Examples
        --------
        >>> # Get median of all data
        >>> plotter.get_percentile(50)
        
        >>> # Get 5th and 95th percentiles for Stimulus phase
        >>> plotter.get_percentile([5, 95], phase='Stimulus')
        
        >>> # Get 95th percentile for Decision condition across all phases
        >>> plotter.get_percentile(95, condition='Decision')
        
        >>> # For diff data: get percentiles of the 'act' group
        >>> plotter.get_percentile([5, 50, 95], phase='Stimulus', diff_group='act')
        
        >>> # For diff data: get percentile for specific direction
        >>> plotter.get_percentile(95, direction='NwWd', diff_group='diff')
        """
        # Validate diff_group for diff data
        if self.data_type == 'diff':
            if diff_group not in ['act', 'bsl', 'diff']:
                raise ValueError(
                    f"diff_group must be 'act', 'bsl', or 'diff' for diff data type, got '{diff_group}'"
                )
        
        # Collect all matching data
        all_data = []
        
        # Determine which phases to iterate over
        phases_to_check = [phase] if phase is not None else list(self.data.keys())
        
        for p in phases_to_check:
            if p not in self.data:
                continue
            
            if self.data_type in ['power', 'sig', 'zscore']:
                # Non-diff data: iterate over conditions
                conditions_to_check = [condition] if condition is not None else list(self.data[p].keys())
                
                for c in conditions_to_check:
                    data_obj = self.data[p].get(c)
                    if data_obj is not None:
                        all_data.append(data_obj.data.ravel())
            
            elif self.data_type == 'diff':
                if self.diff_type == 'condition':
                    # Condition diff: no condition dimension, just phase and direction
                    directions_to_check = [direction] if direction is not None else list(self.data[p].keys())
                    
                    for d in directions_to_check:
                        data_obj = self.data[p].get(d)
                        if data_obj is not None:
                            group_data = data_obj.get_group_data(diff_group)
                            all_data.append(group_data.ravel())
                
                else:
                    # StimType diff: has phase, condition, and direction
                    conditions_to_check = [condition] if condition is not None else list(self.data[p].keys())
                    
                    for c in conditions_to_check:
                        if c not in self.data[p]:
                            continue
                        directions_to_check = [direction] if direction is not None else list(self.data[p][c].keys())
                        
                        for d in directions_to_check:
                            data_obj = self.data[p][c].get(d)
                            if data_obj is not None:
                                group_data = data_obj.get_group_data(diff_group)
                                all_data.append(group_data.ravel())
        
        if not all_data:
            warnings.warn(
                f"No data found for phase={phase}, condition={condition}, direction={direction}. "
                f"Returning NaN."
            )
            if isinstance(percentile, (list, tuple, np.ndarray)):
                return np.full(len(percentile), np.nan)
            return np.nan
        
        # Concatenate all data
        combined_data = np.concatenate(all_data)
        
        # Filter out non-finite values
        finite_data = combined_data[np.isfinite(combined_data)]
        
        if finite_data.size == 0:
            warnings.warn("All data values are non-finite. Returning NaN.")
            if isinstance(percentile, (list, tuple, np.ndarray)):
                return np.full(len(percentile), np.nan)
            return np.nan
        
        # Compute percentile(s)
        return np.percentile(finite_data, percentile)
    
    # =========================================================================
    # Plotting methods
    # =========================================================================
    def plot_coverage(
        self,
        ax_lh,
        ax_rh,
        phase: Optional[Phase] = None,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        sig_only: bool = False,
        tmin: Optional[float] = None,
        tmax: Optional[float] = None,
        to_surface: bool = True,
        electrode_offset_mm: float = 2.0,
        electrode_color: str = "dimgray",
        electrode_size: float = 15.0,
        brain_alpha: float = 0.8,
        view: str = "lateral",
        distance: float = 350,
        subject: str = "fsaverage",
        surf: str = "pial",
        exclude_rois: Optional[List[str]] = None,
    ):
        """
        Plot electrode coverage on brain surface.
        
        If phase/condition/direction are specified, plots electrodes from that
        specific data subset. Otherwise, collects all unique electrodes across
        all loaded data.
        
        Parameters
        ----------
        ax_lh : matplotlib.axes.Axes
            Axes for left hemisphere plot.
        ax_rh : matplotlib.axes.Axes
            Axes for right hemisphere plot.
        phase : Phase, optional
            Specific phase to plot electrodes from.
        condition : Condition, optional
            Specific condition to plot electrodes from.
        direction : str, optional
            Specific direction for diff data.
        sig_only : bool
            If True, only plot electrodes with significance in the time
            window [tmin, tmax].  Requires phase to be specified.
        tmin : float, optional
            Start of the time window for significance filtering (seconds).
        tmax : float, optional
            End of the time window for significance filtering (seconds).
        to_surface : bool
            If True, project electrodes to nearest surface vertex.
            If False, plot at original positions with transparent brain.
        electrode_offset_mm : float
            Offset distance along surface normal in mm (default 2.0).
            Positive values move electrodes outward from the brain surface.
            Only applies when to_surface=True.
        electrode_color : str
            Color for electrodes (default 'dimgray').
        electrode_size : float
            Size of electrode markers (default 15.0).
        brain_alpha : float
            Brain surface transparency (default 0.8).
        view : str
            View angle (default 'lateral').
        distance : float
            Camera distance (default 350).
        subject : str
            FreeSurfer subject (default 'fsaverage').
        surf : str
            Surface to plot (default 'pial').
        exclude_rois : list of str, optional
            ROI labels to exclude from the plot.  Electrodes whose
            parcellation ROI matches any entry will be dropped.
            Default ``None`` (no exclusion).
        """
        if self.recon_dir is None:
            raise ValueError("recon_dir must be specified to plot coverage")
        
        # Get positions
        if phase is not None:
            # Get positions from specific data
            data = self.get_data(phase, condition, direction)
            if data is None:
                warnings.warn(f"No data found for {phase}/{condition}/{direction}")
                return
            positions = data.metadata.positions_fsaverage
            keep = np.ones(len(positions), dtype=bool) if positions is not None else None
            # Exclude ROIs
            if exclude_rois and data.metadata.rois is not None:
                roi_keep = np.array([r not in exclude_rois for r in data.metadata.rois])
                if keep is not None:
                    keep &= roi_keep
            # Filter to significant electrodes
            if sig_only:
                if data.mask is None:
                    warnings.warn("sig_only=True but no significance mask available")
                    return
                times = data.times
                t0 = tmin if tmin is not None else times[0]
                t1 = tmax if tmax is not None else times[-1]
                time_mask = (times >= t0) & (times <= t1)
                sig_in_window = np.any(data.mask[:, time_mask], axis=1)
                if keep is not None:
                    keep &= sig_in_window
            if positions is not None and keep is not None:
                positions = positions[keep]
        else:
            # Collect all unique positions across all data
            all_positions = []
            all_names = set()
            
            for phase_key in self.data:
                phase_data = self.data[phase_key]
                if isinstance(phase_data, dict):
                    for key1, val1 in phase_data.items():
                        if isinstance(val1, dict):
                            # stimType diff: phase -> condition -> direction
                            for key2, val2 in val1.items():
                                if hasattr(val2, 'metadata') and val2.metadata.positions_fsaverage is not None:
                                    for i, name in enumerate(val2.metadata.names):
                                        if name not in all_names:
                                            roi = val2.metadata.rois[i] if val2.metadata.rois else None
                                            if exclude_rois and roi in exclude_rois:
                                                continue
                                            all_names.add(name)
                                            all_positions.append(val2.metadata.positions_fsaverage[i])
                        elif hasattr(val1, 'metadata') and val1.metadata.positions_fsaverage is not None:
                            # power/sig or condition diff
                            for i, name in enumerate(val1.metadata.names):
                                if name not in all_names:
                                    roi = val1.metadata.rois[i] if val1.metadata.rois else None
                                    if exclude_rois and roi in exclude_rois:
                                        continue
                                    all_names.add(name)
                                    all_positions.append(val1.metadata.positions_fsaverage[i])
            
            if not all_positions:
                warnings.warn("No positions available for plotting")
                return
            
            positions = np.array(all_positions)
        
        # Call the plotting function
        plot_electrode_coverage(
            positions_fsaverage=positions,
            subjects_dir=self.recon_dir,
            ax_lh=ax_lh,
            ax_rh=ax_rh,
            subject=subject,
            surf=surf,
            to_surface=to_surface,
            electrode_offset_mm=electrode_offset_mm,
            electrode_color=electrode_color,
            electrode_size=electrode_size,
            brain_alpha=brain_alpha,
            view=view,
            distance=distance,
        )
    
    def plot_hga(
        self,
        ax_lh,
        ax_rh,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        diff_group: DiffDataGroup = 'diff',
        group_by: Optional[Literal['subject', 'roi']] = None,
        group_value: Optional[str] = None,
        hemi: Literal['all', 'left', 'right'] = 'all',
        tmin: Optional[float] = None,
        tmax: Optional[float] = None,
        normalize: Optional[NormalizeType] = None,
        sig_only: bool = False,
        ax_cbar=None,
        to_surface: bool = True,
        electrode_offset_mm: float = 2.0,
        cmap: str = "OrRd",
        clim: Optional[Tuple[float, float]] = None,
        percentiles: Tuple[float, float, float] = (5.0, 50.0, 95.0),
        two_ways_cmap: bool = False,
        size_range: Tuple[float, float] = (10, 30),
        opacity_range: Tuple[float, float] = (0.3, 1.0),
        map_size: bool = True,
        map_opacity: bool = True,
        brain_alpha: float = 0.8,
        view: str = "lateral",
        distance: float = 350,
        subject: str = "fsaverage",
        surf: str = "pial",
        cbar_label: str = "HGA",
        show_titles: bool = True,
        exclude_rois: Optional[List[str]] = None,
        render_mode: str = "points",
        density_bandwidth: float = 15.0,
        density_max_distance: float = 30.0,
        density_alpha: float = 0.8,
        density_clim: Optional[Tuple[float, float]] = None,
    ) -> Optional[Tuple[float, float]]:
        """
        Plot HGA values on brain surface with color, size, and opacity mapping.
        
        Parameters
        ----------
        ax_lh, ax_rh : matplotlib.axes.Axes
            Axes for left and right hemisphere plots.
        phase : Phase
            Phase to plot (e.g., 'Stimulus', 'Response').
        condition : Condition, optional
            Condition to plot. Required for 'power', 'sig', and 'diff' with stimType.
        direction : str, optional
            Direction for diff data (e.g., 'DecRep', 'NwWd').
        diff_group : str
            For diff data type, which group to plot:
            - 'act': Active/greater group (e.g., Nonword, Decision)
            - 'bsl': Baseline/lesser group (e.g., Word, Repeat)
            - 'diff': Difference data (act - bsl), default
            Ignored for non-diff data types.
        group_by : str, optional
            Grouping strategy: 'subject' or 'roi'. If None, uses all electrodes.
        group_value : str, optional
            Specific subject ID or ROI name to select. Required if group_by is specified.
        hemi : str
            Hemisphere to plot: 'all' (default), 'left', or 'right'.
        tmin : float, optional
            Start time of the window to average (seconds). If None, uses data start.
        tmax : float, optional
            End time of the window to average (seconds). If None, uses data end.
        normalize : str, optional
            Normalization method applied before averaging:
            - None: No normalization (default)
            - 'minmax': Subtract minimum, clip to 0
            - 'zscore': Z-score normalization
            - 'baseline': Subtract baseline mean (first 10% of time points)
        sig_only : bool
            If True, only show electrodes that have at least one significant
            time point (mask > 0) within the ``[tmin, tmax]`` window.
            Requires a significance mask to be loaded. Default False.
        ax_cbar : matplotlib.axes.Axes, optional
            Axes for colorbar. If None, no colorbar is drawn.
        to_surface : bool
            If True, project electrodes to nearest surface vertex.
        electrode_offset_mm : float
            Offset distance along surface normal in mm (default 2.0).
            Positive values move electrodes outward from the brain surface.
            Only applies when to_surface=True.
        cmap : str
            Colormap name (default 'OrRd').
        clim : tuple, optional
            Color limits (vmin, vmax). If None, computed from data using percentiles.
        percentiles : tuple
            Percentiles for computing color limits if clim is None.
        two_ways_cmap : bool
            If True, use symmetric limits around zero for diverging colormaps.
        size_range : tuple
            (min_size, max_size) for size mapping.
        opacity_range : tuple
            (min_opacity, max_opacity) for opacity mapping.
        map_size : bool
            Whether to map values to electrode size.
        map_opacity : bool
            Whether to map values to electrode opacity.
        brain_alpha : float
            Brain surface transparency.
        view : str
            View angle (default 'lateral').
        distance : float
            Camera distance.
        subject : str
            FreeSurfer subject (default 'fsaverage').
        surf : str
            Surface to plot (default 'pial').
        cbar_label : str
            Label for colorbar.
        show_titles : bool
            Whether to show hemisphere titles.
        exclude_rois : list of str, optional
            ROI labels to exclude from the plot.  Electrodes whose
            parcellation ROI matches any entry will be dropped.
            Default ``None`` (no exclusion).
        render_mode : str
            ``'points'`` (default), ``'density'``, or ``'both'``.
        density_bandwidth : float
            Gaussian kernel bandwidth in mm for density (default 15).
        density_max_distance : float
            Cut-off distance in mm for density layer (default 30).
        density_alpha : float
            Opacity of the density overlay (default 0.8).
            
        Returns
        -------
        tuple or None
            Color limits (vmin, vmax) used for plotting, or None if no data.
        """
        if self.recon_dir is None:
            raise ValueError("recon_dir must be specified to plot HGA")
        
        # Get data
        data = self.get_data(phase, condition, direction)
        if data is None:
            warnings.warn(f"No data found for phase={phase}, condition={condition}, direction={direction}")
            return None
        
        # Check positions
        if data.metadata.positions_fsaverage is None:
            warnings.warn("No fsaverage positions available for plotting")
            return None
        
        # Apply group and hemisphere filters
        mask = self._get_group_mask(data.metadata, group_by, group_value)
        hemi_mask = self._get_hemi_mask(data.metadata, hemi)
        mask = mask & hemi_mask
        
        # Exclude electrodes in specified ROIs
        if exclude_rois and data.metadata.rois is not None:
            roi_mask = np.array([r not in exclude_rois for r in data.metadata.rois])
            mask = mask & roi_mask
        
        if not np.any(mask):
            warnings.warn(f"No electrodes found for group_by={group_by}, group_value={group_value}, hemi={hemi}")
            return None
        
        # Compute time window indices
        times = data.times
        if tmin is None:
            tmin = times[0]
        if tmax is None:
            tmax = times[-1]
        
        time_mask = (times >= tmin) & (times <= tmax)
        if not np.any(time_mask):
            warnings.warn(f"No time points in range [{tmin}, {tmax}]")
            return None
        
        # Get data array (for diff data, use specified group)
        if self.data_type == 'diff':
            data_array = data.get_group_data(diff_group)
        else:
            data_array = data.data
        
        # Apply mask to data and positions
        data_array = data_array[mask]
        positions = data.metadata.positions_fsaverage[mask]
        
        # Filter to significant electrodes only
        if sig_only:
            if data.mask is None:
                warnings.warn("sig_only=True but no significance mask available")
                return None
            sig_mask_filtered = data.mask[mask]
            sig_in_window = np.any(sig_mask_filtered[:, time_mask], axis=1)
            data_array = data_array[sig_in_window]
            positions = positions[sig_in_window]
        
        # Normalize data if requested (before averaging)
        plot_data = self._normalize_data(data_array, normalize, axis=-1)
        
        # Average HGA over time window
        # plot_data shape: (n_filtered_electrodes, n_times)
        hga_values = np.mean(plot_data[:, time_mask], axis=1)
        
        
        # Call the plotting function
        return plot_hga_brain(
            positions_fsaverage=positions,
            values=hga_values,
            subjects_dir=self.recon_dir,
            ax_lh=ax_lh,
            ax_rh=ax_rh,
            ax_cbar=ax_cbar,
            subject=subject,
            surf=surf,
            to_surface=to_surface,
            electrode_offset_mm=electrode_offset_mm,
            cmap=cmap,
            clim=clim,
            percentiles=percentiles,
            two_ways_cmap=two_ways_cmap,
            size_range=size_range,
            opacity_range=opacity_range,
            map_size=map_size,
            map_opacity=map_opacity,
            brain_alpha=brain_alpha,
            view=view,
            distance=distance,
            cbar_label=cbar_label,
            show_titles=show_titles,
            render_mode=render_mode,
            density_bandwidth=density_bandwidth,
            density_max_distance=density_max_distance,
            density_alpha=density_alpha,
            density_clim=density_clim,
        )

    def _extract_window(self, phase, condition, direction, tmin, tmax,
                        diff_group='diff', sig_only=False, exclude_rois=None,
                        hemi='all'):
        """Return ``(positions_fsaverage, values)`` for a time window -- the same
        per-electrode averaged values that ``plot_hga`` feeds to
        ``plot_hga_brain``. Used to compute density statistics offline. Returns
        ``(None, None)`` when no data/electrodes are available."""
        data = self.get_data(phase, condition, direction)
        if data is None or data.metadata.positions_fsaverage is None:
            return None, None
        mask = self._get_group_mask(data.metadata, None, None)
        mask = mask & self._get_hemi_mask(data.metadata, hemi)
        if exclude_rois and data.metadata.rois is not None:
            mask = mask & np.array([r not in exclude_rois for r in data.metadata.rois])
        if not np.any(mask):
            return None, None
        times = data.times
        time_mask = (times >= tmin) & (times <= tmax)
        if not np.any(time_mask):
            return None, None
        data_array = data.get_group_data(diff_group) if self.data_type == 'diff' else data.data
        data_array = data_array[mask]
        positions = data.metadata.positions_fsaverage[mask]
        if sig_only:
            if data.mask is None:
                return None, None
            sig = data.mask[mask]
            sig_in = np.any(sig[:, time_mask], axis=1)
            data_array = data_array[sig_in]
            positions = positions[sig_in]
        if len(positions) == 0:
            return positions, np.array([])
        values = np.mean(data_array[:, time_mask], axis=1)
        return positions, values

    def get_density_percentile(self, phase, condition, direction, tmin, tmax,
                               step, window_duration, percentile=95.0,
                               diff_group='diff', sig_only=True, exclude_rois=None,
                               bandwidth=15.0, max_distance=30.0,
                               n_sample_windows=15, surf='pial', subject='fsaverage'):
        """Percentile of ``|density|`` over the sliding windows of a video.

        Reproduces the exact surface density field that ``plot_hga_brain`` draws
        (same ``_compute_density_on_surface`` on the same MNI vertices) at a
        subsample of the video's time windows, then returns the requested
        percentile of the active-vertex density magnitudes. Use the returned
        ``vmax`` for a symmetric ``density_clim=(-vmax, vmax)``. Returns ``None``
        if nothing renders (e.g. no significant electrodes)."""
        n_windows = int((tmax - tmin - window_duration) / step) + 1
        if n_windows <= 0:
            return None
        if n_sample_windows and n_sample_windows < n_windows:
            idxs = np.unique(np.linspace(0, n_windows - 1, n_sample_windows).round().astype(int))
        else:
            idxs = np.arange(n_windows)
        mags = []
        for i in idxs:
            t0 = tmin + i * step
            pos, vals = self._extract_window(
                phase, condition, direction, t0, t0 + window_duration,
                diff_group=diff_group, sig_only=sig_only, exclude_rois=exclude_rois)
            if pos is None or len(pos) == 0:
                continue
            for hkey in ('lh', 'rh'):
                hmask = pos[:, 0] < 0 if hkey == 'lh' else pos[:, 0] > 0
                if not np.any(hmask):
                    continue
                entry = _get_surface_cache(self.recon_dir, subject, surf, hkey)
                density, dmask = _compute_density_on_surface(
                    entry['verts_mni_mm'], pos[hmask], vals[hmask],
                    bandwidth=bandwidth, max_distance=max_distance)
                active = density[dmask]
                active = active[active != 0]
                if active.size:
                    mags.append(np.abs(active))
        if not mags:
            return None
        return float(np.percentile(np.concatenate(mags), percentile))

    def _get_group_mask(
        self,
        metadata: ElectrodeMetadata,
        group_by: Optional[Literal['subject', 'roi']] = None,
        group_value: Optional[str] = None,
    ) -> np.ndarray:
        """
        Get boolean mask for electrodes matching the grouping criteria.
        
        Parameters
        ----------
        metadata : ElectrodeMetadata
            Electrode metadata.
        group_by : str, optional
            Grouping strategy: 'subject' or 'roi'. If None, returns all electrodes.
        group_value : str, optional
            Specific subject ID or ROI name to select. Required if group_by is specified.
            
        Returns
        -------
        np.ndarray
            Boolean mask of shape (n_electrodes,).
        """
        n_electrodes = len(metadata)
        
        if group_by is None:
            return np.ones(n_electrodes, dtype=bool)
        
        if group_value is None:
            raise ValueError(f"group_value must be specified when group_by='{group_by}'")
        
        if group_by == 'subject':
            mask = np.array([s == group_value for s in metadata.subjects])
        elif group_by == 'roi':
            if metadata.rois is None:
                raise ValueError("ROI information not available in metadata")
            mask = np.array([r == group_value for r in metadata.rois])
        else:
            raise ValueError(f"Unknown group_by value: {group_by}. Must be 'subject' or 'roi'.")
        
        return mask
    
    def _get_hemi_mask(
        self,
        metadata: ElectrodeMetadata,
        hemi: Literal['all', 'left', 'right'] = 'all',
    ) -> np.ndarray:
        """
        Get boolean mask for electrodes in the specified hemisphere.
        
        Parameters
        ----------
        metadata : ElectrodeMetadata
            Electrode metadata.
        hemi : str
            Hemisphere to select: 'all', 'left', or 'right'.
            
        Returns
        -------
        np.ndarray
            Boolean mask of shape (n_electrodes,).
        """
        n_electrodes = len(metadata)
        
        if hemi == 'all':
            return np.ones(n_electrodes, dtype=bool)
        
        if metadata.hemis is None:
            warnings.warn("Hemisphere information not available in metadata, using all electrodes")
            return np.ones(n_electrodes, dtype=bool)
        
        if hemi == 'left':
            mask = np.array([h == 'L' for h in metadata.hemis])
        elif hemi == 'right':
            mask = np.array([h == 'R' for h in metadata.hemis])
        else:
            raise ValueError(f"Unknown hemi value: {hemi}. Must be 'all', 'left', or 'right'.")
        
        return mask
    
    @staticmethod
    def _normalize_data(
        data: np.ndarray,
        normalize: Optional[NormalizeType] = None,
        axis: int = -1,
    ) -> np.ndarray:
        """
        Normalize HGA data.
        
        Parameters
        ----------
        data : np.ndarray
            Data array to normalize.
        normalize : str, optional
            Normalization method:
            - None: No normalization
            - 'minmax': Subtract minimum along axis, then clip to 0
            - 'zscore': Z-score normalization along axis
            - 'baseline': Subtract baseline mean (first 10% of time points)
        axis : int
            Axis along which to normalize (default -1, time axis).
            
        Returns
        -------
        np.ndarray
            Normalized data.
        """
        if normalize is None:
            return data
        
        data = data.copy()  # Don't modify original
        
        if normalize == 'minmax':
            # Subtract minimum along time axis, clip negatives to 0
            data_min = np.nanmin(data, axis=axis, keepdims=True)
            data = data - data_min
            data = np.where(data < 0, 0, data)
            
        elif normalize == 'zscore':
            # Z-score normalization along time axis
            mean = np.nanmean(data, axis=axis, keepdims=True)
            std = np.nanstd(data, axis=axis, keepdims=True)
            std = np.where(std == 0, 1, std)  # Avoid division by zero
            data = (data - mean) / std
            
        elif normalize == 'baseline':
            # Subtract baseline mean (first 10% of time points)
            n_times = data.shape[axis]
            n_baseline = max(1, int(n_times * 0.1))
            if axis == -1 or axis == data.ndim - 1:
                baseline_mean = np.nanmean(data[..., :n_baseline], axis=axis, keepdims=True)
            else:
                # General case for other axes
                slices = [slice(None)] * data.ndim
                slices[axis] = slice(0, n_baseline)
                baseline_mean = np.nanmean(data[tuple(slices)], axis=axis, keepdims=True)
            data = data - baseline_mean
            
        else:
            raise ValueError(f"Unknown normalize method: {normalize}. "
                           f"Choose from None, 'minmax', 'zscore', 'baseline'.")
        
        return data
    
    def plot_hga_trace(
        self,
        ax,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        diff_group: DiffDataGroup = 'diff',
        group_by: Optional[Literal['subject', 'roi']] = None,
        group_value: Optional[str] = None,
        hemi: Literal['all', 'left', 'right'] = 'all',
        normalize: Optional[NormalizeType] = None,
        color: Optional[str] = None,
        label: Optional[str] = None,
        linewidth: float = 1.5,
        alpha: float = 1.0,
        shade_alpha: float = 0.3,
        show_sem: bool = True,
        show_n_sig: bool = True,
        grid: bool = True,
        despine: bool = True,
        exclude_rois: Optional[List[str]] = None,
        smooth_kernel: Optional[float] = None,
        **kwargs
    ):
        """
        Plot average HGA time course with mean and SEM shading.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on.
        phase : Phase
            Phase to plot (e.g., 'Stimulus', 'Response').
        condition : Condition, optional
            Condition to plot. Required for 'power', 'sig', and 'diff' with stimType.
            Not required for 'diff' with condition type.
        direction : str, optional
            Direction for diff data (e.g., 'DecRep', 'NwWd').
        diff_group : str
            For diff data type, which group to plot:
            - 'act': Active/greater group (e.g., Nonword, Decision)
            - 'bsl': Baseline/lesser group (e.g., Word, Repeat)
            - 'diff': Difference data (act - bsl), default
            Ignored for non-diff data types.
        group_by : str, optional
            Grouping strategy: 'subject' or 'roi'. If None, uses all electrodes.
        group_value : str, optional
            Specific subject ID or ROI name to select. Required if group_by is specified.
        hemi : str
            Hemisphere to plot: 'all' (default), 'left', or 'right'.
        normalize : str, optional
            Normalization method:
            - None: No normalization (default)
            - 'minmax': Subtract minimum, clip to 0
            - 'zscore': Z-score normalization
            - 'baseline': Subtract baseline mean (first 10% of time points)
        color : str, optional
            Line color.
        label : str, optional
            Label for legend.
        linewidth : float
            Line width (default 1.5).
        alpha : float
            Line opacity (default 1.0).
        shade_alpha : float
            SEM shading opacity (default 0.3).
        show_sem : bool
            Whether to show SEM shading (default True).
        show_n_sig : bool
            Whether to annotate the number of significant electrodes
            in the current selection (default True).  The count is
            shown as text in the upper-right corner of the axes.
        grid : bool
            Whether to show grid (default True).
        despine : bool
            Whether to remove top and right spines (default True).
        exclude_rois : list of str, optional
            ROI labels to exclude.  Electrodes whose parcellation ROI
            matches any entry will be dropped.  Default ``None``.
        smooth_kernel : float or None
            Gaussian kernel width (standard deviation in samples) used to
            smooth the mean and SEM traces.  ``None`` (default) or ``0``
            disables smoothing.
        **kwargs
            Additional arguments passed to ax.plot().
            
        Returns
        -------
        line : matplotlib.lines.Line2D
            The plotted line object.
        """
        # Get data
        data = self.get_data(phase, condition, direction)
        if data is None:
            warnings.warn(f"No data found for phase={phase}, condition={condition}, direction={direction}")
            return None
        
        # Get group mask
        mask = self._get_group_mask(data.metadata, group_by, group_value)
        
        # Apply hemisphere filter
        hemi_mask = self._get_hemi_mask(data.metadata, hemi)
        mask = mask & hemi_mask
        
        # Exclude electrodes in specified ROIs
        if exclude_rois and data.metadata.rois is not None:
            roi_mask = np.array([r not in exclude_rois for r in data.metadata.rois])
            mask = mask & roi_mask
        
        if not np.any(mask):
            warnings.warn(f"No electrodes found for group_by={group_by}, group_value={group_value}, hemi={hemi}")
            return None
        
        # Get data array (for diff data, use specified group)
        if self.data_type == 'diff':
            data_array = data.get_group_data(diff_group)
        else:
            data_array = data.data
        
        # Extract data for the group and normalize
        group_data = self._normalize_data(data_array[mask], normalize, axis=-1)  # (n_group_electrodes, n_times)
        times = data.times
        n_electrodes = group_data.shape[0]
        
        # Count significant electrodes
        n_sig = None
        if data.mask is not None:
            sig_mask_filtered = data.mask[mask]
            n_sig = int(np.sum(np.any(sig_mask_filtered, axis=1)))
        
        # Render mean ± SEM trace
        line = self._render_trace(
            ax=ax, times=times, data_2d=group_data,
            color=color, label=label, linewidth=linewidth, alpha=alpha,
            shade_alpha=shade_alpha, show_sem=show_sem,
            grid=grid, despine=despine,
            xlabel='Time (s)', ylabel='HGA',
            smooth_kernel=smooth_kernel,
            **kwargs,
        )
        
        # Annotate significant electrode count
        if show_n_sig and n_sig is not None:
            ax.text(
                0.98, 0.98,
                f'n(sig)={n_sig}/{n_electrodes}',
                transform=ax.transAxes,
                ha='right', va='top',
                fontsize=9, color='dimgray',
            )
        
        return line
    
    def plot_hga_heatmap(
        self,
        ax,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        diff_group: DiffDataGroup = 'diff',
        group_by: Optional[Literal['subject', 'roi']] = None,
        group_value: Optional[str] = None,
        hemi: Literal['all', 'left', 'right'] = 'all',
        normalize: Optional[NormalizeType] = None,
        mask_cluster: bool = False,
        sorted: bool = False,
        cmap: str = 'RdBu_r',
        clim: Optional[Tuple[float, float]] = None,
        percentiles: Tuple[float, float] = (5.0, 95.0),
        two_ways_cmap: bool = True,
        pad_to: Optional[int] = None,
        despine: bool = True,
        show_colorbar: bool = False,
        cbar_label: str = 'HGA',
        exclude_rois: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Plot HGA heatmap with electrodes on y-axis and time on x-axis.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on.
        phase : Phase
            Phase to plot (e.g., 'Stimulus', 'Response').
        condition : Condition, optional
            Condition to plot. Required for 'power', 'sig', and 'diff' with stimType.
            Not required for 'diff' with condition type.
        direction : str, optional
            Direction for diff data (e.g., 'DecRep', 'NwWd').
        diff_group : str
            For diff data type, which group to plot:
            - 'act': Active/greater group (e.g., Nonword, Decision)
            - 'bsl': Baseline/lesser group (e.g., Word, Repeat)
            - 'diff': Difference data (act - bsl), default
            Ignored for non-diff data types.
        group_by : str, optional
            Grouping strategy: 'subject' or 'roi'. If None, uses all electrodes.
        group_value : str, optional
            Specific subject ID or ROI name to select. Required if group_by is specified.
        hemi : str
            Hemisphere to plot: 'all' (default), 'left', or 'right'.
        normalize : str, optional
            Normalization method:
            - None: No normalization (default)
            - 'minmax': Subtract minimum, clip to 0
            - 'zscore': Z-score normalization
            - 'baseline': Subtract baseline mean (first 10% of time points)
        mask_cluster : bool
            If True, zero out time points that are not part of a significant
            cluster for each electrode. Requires a significance mask to be
            loaded (via ``_load_significance_masks``). Default False.
        sorted : bool
            If True, sort electrodes by the onset time of their first
            significant cluster (earliest first at bottom). Electrodes
            with no significant cluster are placed at the top.
            Requires a significance mask. Default False.
        cmap : str
            Colormap name (default 'RdBu_r').
        clim : tuple, optional
            Color limits (vmin, vmax). If None, computed from data using percentiles.
        percentiles : tuple
            Percentiles for computing color limits if clim is None.
        two_ways_cmap : bool
            If True, use symmetric limits around zero (default True).
        pad_to : int, optional
            Pad electrode dimension to this number with NaN, centering real data.
        despine : bool
            Whether to remove all spines (default True).
        show_colorbar : bool
            Whether to show colorbar (default False).
        cbar_label : str
            Label for colorbar.
        exclude_rois : list of str, optional
            ROI labels to exclude.
        **kwargs
            Additional arguments passed to ax.imshow().
            
        Returns
        -------
        im : matplotlib.image.AxesImage
            The imshow object.
        """
        # Get data
        data = self.get_data(phase, condition, direction)
        if data is None:
            warnings.warn(f"No data found for phase={phase}, condition={condition}, direction={direction}")
            return None
        
        # Get group mask
        mask = self._get_group_mask(data.metadata, group_by, group_value)
        
        # Apply hemisphere filter
        hemi_mask = self._get_hemi_mask(data.metadata, hemi)
        mask = mask & hemi_mask
        
        # Apply ROI exclusion
        if exclude_rois and data.metadata.rois is not None:
            roi_mask = np.array([r not in exclude_rois for r in data.metadata.rois])
            mask = mask & roi_mask
        
        if not np.any(mask):
            warnings.warn(f"No electrodes found for group_by={group_by}, group_value={group_value}, hemi={hemi}")
            return None
        
        # Get data array (for diff data, use specified group)
        if self.data_type == 'diff':
            data_array = data.get_group_data(diff_group)
        else:
            data_array = data.data
        
        # Extract data for the group and normalize
        group_data = self._normalize_data(data_array[mask], normalize, axis=-1)  # (n_group_electrodes, n_times)
        times = data.times
        n_electrodes = group_data.shape[0]
        
        # Get significance mask for this electrode selection
        sig_mask = data.mask[mask] if data.mask is not None else None
        
        # Apply mask_cluster: set non-significant time points to NaN
        if mask_cluster:
            if sig_mask is not None:
                group_data = group_data.astype(float).copy()
                group_data[sig_mask == 0] = np.nan
            else:
                warnings.warn("mask_cluster=True but no significance mask available; ignoring.")
        
        # Sort electrodes by onset of first significant cluster
        if sorted:
            if sig_mask is not None:
                # For each electrode, find the first time index where mask == 1
                first_sig = np.full(n_electrodes, sig_mask.shape[1])  # default: beyond last time
                for i in range(n_electrodes):
                    sig_indices = np.where(sig_mask[i] > 0)[0]
                    if len(sig_indices) > 0:
                        first_sig[i] = sig_indices[0]
                # Sort: earliest onset at top of heatmap (highest index, since origin='lower')
                sort_order = np.argsort(first_sig)
                group_data = group_data[sort_order]
                if sig_mask is not None:
                    sig_mask = sig_mask[sort_order]
            else:
                warnings.warn("sorted=True but no significance mask available; ignoring.")
        
        return self._render_heatmap(
            ax=ax, data_2d=group_data, times=times,
            cmap=cmap, clim=clim, percentiles=percentiles,
            two_ways_cmap=two_ways_cmap, pad_to=pad_to,
            despine=despine, show_colorbar=show_colorbar,
            cbar_label=cbar_label,
            xlabel='Time (s)', ylabel='Electrodes',
            **kwargs,
        )
    
    def plot_sig_count_trace(
        self,
        ax,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        group_by: Optional[Literal['subject', 'roi']] = None,
        group_value: Optional[str] = None,
        hemi: Literal['all', 'left', 'right'] = 'all',
        tmin: Optional[float] = None,
        tmax: Optional[float] = None,
        as_ratio: bool = False,
        smooth: bool = False,
        sigma: float = 2.0,
        smooth_kernel: Optional[float] = None,
        show_zero_lines: bool = True,
        color: Optional[str] = None,
        label: Optional[str] = None,
        linewidth: float = 1.5,
        fontsize: float = 12,
        alpha: float = 1.0,
        grid: bool = True,
        despine: bool = True,
        exclude_rois: Optional[List[str]] = None,
        **kwargs
    ):
        """
        Plot the number (or ratio) of significant electrodes over time.
        
        For a given phase, condition/direction, and ROI (or other grouping),
        this method counts how many electrodes are significant at each time
        point using the pre-loaded significance mask and plots the result
        as a time course, styled similarly to ``plot_hga_trace``.
        
        Parameters
        ----------
        ax : matplotlib.axes.Axes
            Axes to plot on.
        phase : Phase
            Phase to plot (e.g., 'Stimulus', 'Response').
        condition : Condition, optional
            Condition to plot. Required for 'power', 'sig', and 'diff' with
            stimType / neighborhoodNonword.
        direction : str, optional
            Direction for diff data (e.g., 'DecRep', 'NwWd').
        group_by : str, optional
            Grouping strategy: 'subject' or 'roi'. If None, uses all
            electrodes.
        group_value : str, optional
            Specific subject ID or ROI name to select. Required if
            ``group_by`` is specified.
        hemi : str
            Hemisphere filter: 'all' (default), 'left', or 'right'.
        tmin : float, optional
            Start time in seconds. If None, uses the earliest available time.
        tmax : float, optional
            End time in seconds. If None, uses the latest available time.
        as_ratio : bool
            If True, plot the ratio of significant electrodes (0-1) instead
            of the raw count (default False).
        smooth : bool
            If True, apply Gaussian smoothing to the sig-count trace before
            plotting (default False).  Kept for backward compatibility;
            ``smooth_kernel`` takes precedence when supplied.
        sigma : float
            Standard deviation (in samples) of the Gaussian kernel used when
            ``smooth=True`` (default 2.0).
        smooth_kernel : float or None
            Unified Gaussian smoothing parameter shared across all
            line-plot methods.  Gaussian kernel width (standard deviation
            in samples) applied to the sig-count trace.  ``None`` (default)
            or ``0`` disables smoothing.  When supplied it overrides the
            ``smooth``/``sigma`` pair.
        show_zero_lines : bool
            If True, draw dashed reference lines at t=0 and y=0
            (default True).
        color : str, optional
            Line color.
        label : str, optional
            Label for legend.
        linewidth : float
            Line width (default 1.5).
        fontsize : float
            Font size for axis labels and tick labels (default 12).
        alpha : float
            Line opacity (default 1.0).
        grid : bool
            Whether to show grid (default True).
        despine : bool
            Whether to remove top and right spines (default True).
        **kwargs
            Additional arguments passed to ``ax.plot()``.
            
        Returns
        -------
        line : matplotlib.lines.Line2D or None
            The plotted line object, or None if data/mask is unavailable.
        """
        # Get data object
        data = self.get_data(phase, condition, direction)
        if data is None:
            warnings.warn(
                f"No data found for phase={phase}, condition={condition}, "
                f"direction={direction}"
            )
            return None
        
        # Check mask availability
        if data.mask is None:
            warnings.warn(
                f"No significance mask available for phase={phase}, "
                f"condition={condition}, direction={direction}. "
                "Call _load_significance_masks() first."
            )
            return None
        
        # Build electrode filter
        elec_mask = self._get_group_mask(data.metadata, group_by, group_value)
        hemi_mask = self._get_hemi_mask(data.metadata, hemi)
        elec_mask = elec_mask & hemi_mask
        
        # Apply ROI exclusion
        if exclude_rois and data.metadata.rois is not None:
            roi_mask = np.array([r not in exclude_rois for r in data.metadata.rois])
            elec_mask = elec_mask & roi_mask
        
        if not np.any(elec_mask):
            warnings.warn(
                f"No electrodes found for group_by={group_by}, "
                f"group_value={group_value}, hemi={hemi}"
            )
            return None
        
        # Count significant electrodes at each time point
        sig_mask = data.mask[elec_mask]  # (n_selected, n_times)
        sig_count = np.sum(sig_mask, axis=0).astype(float)  # (n_times,)
        
        if as_ratio:
            n_total = sig_mask.shape[0]
            sig_count = sig_count / n_total if n_total > 0 else sig_count
        
        times = data.times
        
        # Apply time window
        t_mask = np.ones(len(times), dtype=bool)
        if tmin is not None:
            t_mask &= times >= tmin
        if tmax is not None:
            t_mask &= times <= tmax
        times = times[t_mask]
        sig_count = sig_count[t_mask]
        
        # Gaussian smoothing (smooth_kernel is the unified parameter;
        # smooth/sigma retained for backward compatibility)
        _kernel = smooth_kernel if smooth_kernel is not None else (sigma if smooth else None)
        sig_count = self._gaussian_smooth(sig_count, _kernel)
        
        # Plot
        plot_kwargs = dict(linewidth=linewidth, alpha=alpha)
        if color is not None:
            plot_kwargs['color'] = color
        if label is not None:
            plot_kwargs['label'] = label
        plot_kwargs.update(kwargs)
        
        line, = ax.plot(times, sig_count, **plot_kwargs)
        
        # Zero reference lines
        if show_zero_lines:
            ax.axhline(0, color='grey', linewidth=0.8, linestyle='--', zorder=0)
            ax.axvline(0, color='grey', linewidth=0.8, linestyle='--', zorder=0)
        
        # Styling
        if grid:
            ax.grid(True, alpha=0.3)
        
        if despine:
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        
        ax.set_xlabel('Time (s)', fontsize=fontsize)
        if as_ratio:
            ax.set_ylabel('Sig. electrode ratio', fontsize=fontsize)
        else:
            ax.set_ylabel('Sig. electrode count', fontsize=fontsize)
        ax.tick_params(labelsize=fontsize)
        
        return line
    
    def get_available_groups(
        self,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        group_by: Literal['subject', 'roi'] = 'subject',
    ) -> List[str]:
        """
        Get list of available groups (subjects or ROIs) for the specified data.
        
        Parameters
        ----------
        phase : Phase
            Phase to query.
        condition : Condition, optional
            Condition to query.
        direction : str, optional
            Direction for diff data.
        group_by : str
            Grouping strategy: 'subject' or 'roi'.
            
        Returns
        -------
        list
            List of unique group values.
        """
        data = self.get_data(phase, condition, direction)
        if data is None:
            return []
        
        if group_by == 'subject':
            return sorted(set(data.metadata.subjects))
        elif group_by == 'roi':
            if data.metadata.rois is None:
                return []
            return sorted(set(r for r in data.metadata.rois if r is not None))
        else:
            raise ValueError(f"Unknown group_by value: {group_by}")

    # =========================================================================
    # ROI color management / pie charts
    # =========================================================================
    def _iter_data_objects(self):
        """Yield every loaded HGAData / HGADiffData object, regardless of the
        nesting depth of ``self.data`` (2 levels for power/sig/condition-diff,
        3 levels for stimType / neighborhood diff)."""
        for lvl1 in self.data.values():
            if not isinstance(lvl1, dict):
                continue
            for v1 in lvl1.values():
                if isinstance(v1, dict):
                    for v2 in v1.values():
                        if v2 is not None:
                            yield v2
                elif v1 is not None:
                    yield v1

    def get_loaded_rois(self) -> List[str]:
        """Return the sorted list of unique ROI labels present in any loaded
        data object. ``None`` ROI labels are reported as ``'Unknown'``."""
        rois = set()
        for obj in self._iter_data_objects():
            if obj.metadata.rois is None:
                continue
            for r in obj.metadata.rois:
                rois.add(r if r is not None else 'Unknown')
        return sorted(rois)

    def _build_roi_colors(
        self,
        rois: Optional[List[str]] = None,
    ) -> Dict[str, tuple]:
        """
        Build a deterministic ROI -> RGBA color mapping.

        Parameters
        ----------
        rois : list of str, optional
            ROI labels to assign colors to. If None, uses every ROI found in
            the loaded data (via :meth:`get_loaded_rois`).

        Returns
        -------
        dict
            Mapping from ROI label to an RGBA color tuple. The ordering of
            ``rois`` (sorted by default) determines the color assignment, so
            the same ROI always receives the same color for a given dataset.
        """
        if rois is None:
            rois = self.get_loaded_rois()

        # Qualitative palette (up to 60 distinct colors), then fall back to a
        # continuous colormap if there are more ROIs than that.
        palette = []
        for cmap_name in ('tab20', 'tab20b', 'tab20c'):
            palette.extend(plt.get_cmap(cmap_name).colors)

        n = max(len(rois), 1)
        colors: Dict[str, tuple] = {}
        for i, roi in enumerate(rois):
            if i < len(palette):
                colors[roi] = tuple(palette[i])
            else:
                colors[roi] = plt.get_cmap('hsv')((i % n) / n)
        return colors

    def plot_roi_pie(
        self,
        phase: Phase,
        condition: Optional[Condition] = None,
        direction: Optional[str] = None,
        ax=None,
        threshold: float = 0.05,
        roi_colors: Optional[Dict[str, tuple]] = None,
        hemi: Literal['all', 'left', 'right'] = 'all',
        exclude_rois: Optional[List[str]] = None,
        sig_only: bool = True,
        tmin: Optional[float] = None,
        tmax: Optional[float] = None,
        other_label: str = 'Other',
        other_color: tuple = (0.7, 0.7, 0.7, 1.0),
        autopct: Optional[str] = '%1.1f%%',
        label_type: Literal['percent', 'count', 'both'] = 'percent',
        label_min: float = 0.0,
        pctdistance: float = 0.75,
        gap: float = 1.0,
        startangle: float = 90,
        title: Optional[str] = None,
        fontsize: float = 9,
        **pie_kwargs,
    ):
        """
        Draw a pie chart of the ROI composition of electrodes.

        For the requested phase/condition/direction, this counts how many
        electrodes fall in each ROI (optionally only the significant ones) and
        plots their proportions as a pie chart. ROIs whose share of the total
        is below ``threshold`` are merged into a single ``other_label`` slice.

        Parameters
        ----------
        phase : Phase
            Phase to plot (e.g., 'Stimulus', 'Delay', 'Response').
        condition : Condition, optional
            Condition to plot. Required for 'power'/'sig' data and for 'diff'
            data with stimType / neighborhood(Nonword) diff types.
        direction : str, optional
            Direction for diff data (e.g., 'WdNw', 'DecRep'). Required for
            'diff' data.
        ax : matplotlib.axes.Axes, optional
            Axes to draw on. A new figure/axes is created if None.
        threshold : float
            ROIs whose fraction of the total electrode count is strictly below
            this value are merged into the ``other_label`` slice (default 0.05,
            i.e. 5%). Use 0 to keep every ROI separate.
        roi_colors : dict, optional
            Mapping from ROI label to color. Overrides/extends the plotter's
            default mapping (``self.roi_colors``). Any ROI not covered by either
            mapping is assigned a fallback color on the fly.
        hemi : str
            Hemisphere filter: 'all' (default), 'left', or 'right'.
        exclude_rois : list of str, optional
            ROI labels to drop before counting (e.g. white matter / unknown).
        sig_only : bool
            If True (default), count only electrodes that are significant at
            at least one time point within ``[tmin, tmax]``. If False, count
            every electrode in the data.
        tmin, tmax : float, optional
            Time window (seconds) used when ``sig_only=True``. Defaults to the
            full available time range.
        other_label : str
            Label for the merged small-ROI slice (default 'Other').
        other_color : tuple
            Color for the merged slice (default light grey).
        autopct : str or callable, optional
            Controls the per-slice labels. Pass None to hide all slice labels.
            If a string, it is used as the percentage format (default
            ``'%1.1f%%'``) and combined with ``label_type``. If a callable, it
            is forwarded to ``ax.pie()`` as-is and ``label_type``/``label_min``
            are ignored.
        label_type : {'percent', 'count', 'both'}
            What to annotate on each slice: 'percent' (default) shows the
            percentage share, 'count' shows the absolute electrode count, and
            'both' shows the count with the percentage in parentheses.
        label_min : float
            Slices whose fraction of the total is strictly below this value are
            left unlabelled (default 0.0, i.e. label every slice). Use e.g.
            0.03 to hide labels on slices smaller than 3%.
        pctdistance : float
            Radial distance of the slice labels from the centre, as a fraction
            of the radius (default 0.75; larger values push labels outward).
        gap : float
            Width (in points) of the white border drawn between slices to
            visually separate them (default 1.0; use 0 for no gap).
        startangle : float
            Starting angle for the first wedge (default 90).
        title : str, optional
            Axes title. A descriptive default is generated if None.
        fontsize : float
            Font size for labels and title (default 9).
        **pie_kwargs
            Additional keyword arguments forwarded to ``ax.pie()``.

        Returns
        -------
        ax : matplotlib.axes.Axes or None
            The axes the pie was drawn on, or None if no data/electrodes were
            available.
        """
        data = self.get_data(phase, condition, direction)
        if data is None:
            warnings.warn(
                f"No data found for phase={phase}, condition={condition}, "
                f"direction={direction}"
            )
            return None

        if data.metadata.rois is None:
            warnings.warn("ROI information not available in metadata")
            return None

        rois = np.array(
            [r if r is not None else 'Unknown' for r in data.metadata.rois]
        )

        # Electrode selection: hemisphere + ROI exclusion (+ significance)
        elec_mask = self._get_hemi_mask(data.metadata, hemi)
        if exclude_rois:
            elec_mask = elec_mask & np.array([r not in exclude_rois for r in rois])

        if sig_only:
            if data.mask is None:
                warnings.warn(
                    "sig_only=True but no significance mask available; "
                    "counting all electrodes instead."
                )
            else:
                t_mask = np.ones(len(data.times), dtype=bool)
                if tmin is not None:
                    t_mask &= data.times >= tmin
                if tmax is not None:
                    t_mask &= data.times <= tmax
                sig_elec = data.mask[:, t_mask].any(axis=1)
                elec_mask = elec_mask & sig_elec

        if not np.any(elec_mask):
            warnings.warn(
                f"No electrodes found for phase={phase}, condition={condition}, "
                f"direction={direction}, hemi={hemi}, sig_only={sig_only}"
            )
            return None

        # Count electrodes per ROI
        counts = Counter(rois[elec_mask])
        total = sum(counts.values())

        # Merge ROIs below the threshold into a single 'Other' slice
        kept = {roi: c for roi, c in counts.items() if c / total >= threshold}
        other_count = total - sum(kept.values())

        # Largest slice first; 'Other' always rendered last
        ordered = sorted(kept.items(), key=lambda kv: kv[1], reverse=True)
        labels = [roi for roi, _ in ordered]
        sizes = [c for _, c in ordered]
        if other_count > 0:
            labels.append(other_label)
            sizes.append(other_count)

        # Resolve colors: plotter default, overridden by user-supplied mapping,
        # with an on-the-fly fallback for anything still missing.
        color_map = dict(self.roi_colors)
        if roi_colors:
            color_map.update(roi_colors)
        fallback = self._build_roi_colors(
            [lbl for lbl in labels if lbl != other_label and lbl not in color_map]
        )
        slice_colors = []
        for lbl in labels:
            if lbl == other_label:
                slice_colors.append(other_color)
            else:
                slice_colors.append(color_map.get(lbl, fallback.get(lbl)))

        if ax is None:
            _, ax = plt.subplots(figsize=(5, 5))

        # Build the per-slice label formatter. A string ``autopct`` selects the
        # percentage format and is combined with ``label_type`` / ``label_min``;
        # None hides labels and a callable is passed straight through.
        if autopct is None or callable(autopct):
            slice_label_fn = autopct
        else:
            pct_fmt = autopct
            # matplotlib invokes the callback once per wedge in plotting order,
            # so we can pair each percentage with its absolute count here.
            count_iter = iter(sizes)

            def slice_label_fn(pct):
                count = next(count_iter)
                if pct < label_min * 100:
                    return ''
                if label_type == 'count':
                    return f'{count:d}'
                if label_type == 'both':
                    return f'{count:d}\n({pct_fmt % pct})'
                return pct_fmt % pct

        # A white border between wedges reads as a small gap between slices.
        wedgeprops = dict(pie_kwargs.pop('wedgeprops', {}) or {})
        if gap:
            wedgeprops.setdefault('edgecolor', 'white')
            wedgeprops.setdefault('linewidth', gap)

        ax.pie(
            sizes,
            labels=labels,
            colors=slice_colors,
            autopct=slice_label_fn,
            pctdistance=pctdistance,
            startangle=startangle,
            textprops={'fontsize': fontsize},
            wedgeprops=wedgeprops,
            **pie_kwargs,
        )
        ax.set_aspect('equal')

        if title is None:
            parts = [str(phase)]
            if condition is not None:
                parts.append(str(condition))
            if direction is not None:
                parts.append(str(direction))
            sig_tag = 'sig.' if sig_only else 'all'
            # Show the significance time window when one is restricted
            if sig_only and (tmin is not None or tmax is not None):
                t0 = tmin if tmin is not None else data.times[0]
                t1 = tmax if tmax is not None else data.times[-1]
                sig_tag += f" {t0:g}-{t1:g}s"
            title = f"{' - '.join(parts)} ({sig_tag} n={total})"
        ax.set_title(title, fontsize=fontsize + 1)

        return ax


# =============================================================================
# Utility functions
# =============================================================================
def list_available_files(
    bids_root: str,
    subject: str,
    data_type: DataType,
    reference: str = 'car'
) -> List[str]:
    """
    List all available epoch files for a subject.
    
    Parameters
    ----------
    bids_root : str
        BIDS root directory.
    subject : str
        Subject ID.
    data_type : DataType
        Data type ('power', 'sig', 'diff', 'zscore').
    reference : str
        Reference scheme.
        
    Returns
    -------
    List[str]
        List of available file paths.
    """
    datatype_map = {
        'power': 'epoch(band)(power)',
        'sig': 'epoch(band)(sig)',
        'diff': 'epoch(band)(diff)',
        'zscore': 'epoch(band)(zscore)'
    }
    
    datatype_folder = datatype_map.get(data_type)
    if not datatype_folder:
        return []
    
    folder_path = os.path.join(
        bids_root, 
        f'derivatives/epoch({reference})',
        f'sub-{subject}',
        datatype_folder
    )
    
    if os.path.exists(folder_path):
        return sorted(os.listdir(folder_path))
    return []


# =============================================================================
# Surface mapping utilities
# =============================================================================
def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    Compute vertex normals from surface mesh.
    
    Parameters
    ----------
    verts : np.ndarray
        Vertex coordinates, shape (N, 3).
    faces : np.ndarray
        Face indices, shape (M, 3).
        
    Returns
    -------
    np.ndarray
        Vertex normals, shape (N, 3), normalized.
    """
    # Initialize vertex normals
    vertex_normals = np.zeros_like(verts)
    
    # Compute face normals
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    
    # Cross product for face normals
    face_normals = np.cross(v1 - v0, v2 - v0)
    
    # Accumulate face normals to vertices
    for i in range(3):
        np.add.at(vertex_normals, faces[:, i], face_normals)
    
    # Normalize
    norms = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    norms[norms == 0] = 1  # Avoid division by zero
    vertex_normals = vertex_normals / norms

    return vertex_normals


# ── Surface geometry cache ──────────────────────────────────────────────────
# Reading a FreeSurfer pial (~163k verts/hemi), transforming every vertex to MNI
# (mne.vertex_to_mni), building a KD-tree over it, and computing vertex normals
# are all deterministic in (subject, surf, hemi) and independent of which
# electrodes are being plotted. They dominate the per-panel CPU cost, so load
# once per process and reuse across every panel and figure.
_SURFACE_CACHE: Dict[Tuple[str, str, str, str], dict] = {}


def _get_surface_cache(subjects_dir: str, subject: str, surf: str, hemi: str) -> dict:
    """Return cached surface geometry for ``(subject, surf, hemi)``.

    Loads once, then reuses. Entry keys: ``verts`` (surface coords),
    ``faces``, ``verts_mni_mm`` (every vertex in MNI mm), ``tree`` (cKDTree over
    ``verts_mni_mm``), and ``normals`` (per-vertex, computed lazily).
    """
    key = (os.path.abspath(subjects_dir), subject, surf, hemi)
    entry = _SURFACE_CACHE.get(key)
    if entry is None:
        verts, faces = read_surface(
            os.path.join(subjects_dir, subject, "surf", f"{hemi}.{surf}")
        )
        hemi_code = 0 if hemi == "lh" else 1
        verts_mni_mm = mne.vertex_to_mni(
            np.arange(verts.shape[0], dtype=int), hemi_code, subject, subjects_dir
        )
        entry = {
            'verts': verts,
            'faces': faces,
            'verts_mni_mm': verts_mni_mm,
            'tree': cKDTree(verts_mni_mm),
            'normals': None,  # filled on first use by _get_surface_normals
        }
        _SURFACE_CACHE[key] = entry
    return entry


def _get_surface_normals(entry: dict) -> np.ndarray:
    """Per-vertex normals for a cached surface entry, computed once."""
    if entry['normals'] is None:
        entry['normals'] = _compute_vertex_normals(entry['verts'], entry['faces'])
    return entry['normals']


def clear_surface_cache():
    """Drop all cached surface geometry (frees memory)."""
    _SURFACE_CACHE.clear()


# ── Optional cortex decimation (display only) ───────────────────────────────
# Decimating the pial makes CPU (software) rendering faster with little visible
# change (smoothness comes from vertex normals + lighting, not raw polygon
# count). We decimate ONLY the display cortex: electrode projection and density
# still use the full-resolution surface via _get_surface_cache(), so accuracy is
# unaffected. mne.viz.Brain loads its cortex from subjects_dir/surf, so we write
# the decimated pial into a cache subjects_dir and point the Brain there.
# Default off; enable with the BRAIN_DECIMATE_TARGET env var, set_decimate_target(),
# or the decimate_target= argument.
_DECIMATE_TARGET = (int(os.environ['BRAIN_DECIMATE_TARGET'])
                    if os.environ.get('BRAIN_DECIMATE_TARGET') else None)
_DECIMATED_DIR_CACHE: Dict[Tuple[str, str, str, int], str] = {}


def set_decimate_target(target: Optional[int]):
    """Set the default cortex-decimation target (vertices) for brain plots.

    ``None`` disables decimation (full-resolution pial). Typical value: 50000.
    """
    global _DECIMATE_TARGET
    _DECIMATE_TARGET = int(target) if target else None


def _decimate_surface(verts: np.ndarray, faces: np.ndarray, target: int):
    """Decimate a triangular surface to ~target vertices via PyVista decimate_pro."""
    n0 = len(verts)
    if target is None or target >= n0:
        return verts, faces
    vtk_faces = np.hstack(
        [np.full((len(faces), 1), 3), faces]).astype(np.int64).ravel()
    mesh = pv.PolyData(verts, vtk_faces)
    reduction = max(0.0, min(0.95, 1.0 - target / n0))
    dec = mesh.decimate_pro(reduction)
    dv = np.asarray(dec.points)
    df = dec.faces.reshape(-1, 4)[:, 1:]
    return dv, df


def _get_decimated_subjects_dir(subjects_dir, subject, surf, target) -> str:
    """Return a cache subjects_dir holding decimated {lh,rh}.{surf} for the Brain.

    Written once to disk (and memoized per process). Falls back to the original
    subjects_dir if decimation is disabled or writing fails.
    """
    if not target:
        return subjects_dir
    key = (os.path.abspath(subjects_dir), subject, surf, int(target))
    cached = _DECIMATED_DIR_CACHE.get(key)
    if cached:
        return cached
    try:
        from nibabel.freesurfer.io import write_geometry
        base = os.environ.get(
            'BRAIN_RENDER_CACHE_DIR',
            os.path.join(os.path.expanduser('~'), '.cache', 'brain_render'))
        cache_dir = os.path.join(base, f'{subject}_dec{int(target)}')
        surf_dir = os.path.join(cache_dir, subject, 'surf')
        os.makedirs(surf_dir, exist_ok=True)
        for hemi in ('lh', 'rh'):
            out = os.path.join(surf_dir, f'{hemi}.{surf}')
            if not os.path.exists(out):
                entry = _get_surface_cache(subjects_dir, subject, surf, hemi)
                dv, df = _decimate_surface(entry['verts'], entry['faces'], target)
                write_geometry(out, dv, df)
        _DECIMATED_DIR_CACHE[key] = cache_dir
        return cache_dir
    except Exception as exc:
        print(f"[brain-render] decimation disabled (fell back to full-res): {exc}",
              file=sys.stderr)
        return subjects_dir


def _map_to_surface_nearest(
    coords_mni_mm: np.ndarray,
    subjects_dir: str,
    subject: str = "fsaverage",
    surf: str = "pial",
    hemi: str = "lh",
    offset_mm: float = 0.0,
) -> np.ndarray:
    """
    Map points to nearest vertex on brain surface with optional normal offset.
    
    Parameters
    ----------
    coords_mni_mm : np.ndarray
        Coordinates in MNI mm, shape (N, 3).
    subjects_dir : str
        FreeSurfer subjects directory.
    subject : str
        Subject name (default 'fsaverage').
    surf : str
        Surface name (default 'pial').
    hemi : str
        Hemisphere ('lh' or 'rh').
    offset_mm : float
        Offset distance along surface normal in mm (positive = outward).
        Default is 0.0 (no offset).
        
    Returns
    -------
    np.ndarray
        Surface coordinates in meters, shape (N, 3).
        If offset_mm > 0, points are displaced outward from the surface.
    """
    if len(coords_mni_mm) == 0:
        return np.empty((0, 3), float)

    # Cached surface load + vertex->MNI transform + KD-tree (per subject/surf/hemi)
    entry = _get_surface_cache(subjects_dir, subject, surf, hemi)
    verts_m = entry['verts']

    # Find nearest vertices (only per-call work now)
    _, idx = entry['tree'].query(coords_mni_mm, k=1)

    # Get surface positions
    surface_pts = verts_m[idx]

    # Apply offset along surface normals if requested
    if offset_mm > 0:
        normals_at_pts = _get_surface_normals(entry)[idx]
        # Convert offset from mm to meters
        offset_m = offset_mm / 1000.0
        surface_pts = surface_pts + normals_at_pts * offset_m

    return surface_pts


def plot_electrode_coverage(
    positions_fsaverage: np.ndarray,
    subjects_dir: str,
    ax_lh,
    ax_rh,
    subject: str = "fsaverage",
    surf: str = "pial",
    to_surface: bool = True,
    electrode_offset_mm: float = 2.0,
    electrode_color: str = "dimgray",
    electrode_size: float = 15.0,
    brain_alpha: float = 0.8,
    view: str = "lateral",
    distance: float = 350,
):
    """
    Plot electrode coverage on fsaverage brain.
    
    Parameters
    ----------
    positions_fsaverage : np.ndarray
        Electrode positions in fsaverage MRI space (mm), shape (N, 3).
    subjects_dir : str
        FreeSurfer subjects directory (recon_dir).
    ax_lh : matplotlib.axes.Axes
        Axes for left hemisphere plot.
    ax_rh : matplotlib.axes.Axes
        Axes for right hemisphere plot.
    subject : str
        FreeSurfer subject name (default 'fsaverage').
    surf : str
        Surface to plot (default 'pial').
    to_surface : bool
        If True, project electrodes to nearest surface vertex.
        If False, plot electrodes at original positions with more transparent brain.
    electrode_offset_mm : float
        Offset distance along surface normal in mm (default 2.0).
        Positive values move electrodes outward from the brain surface.
        Only applies when to_surface=True.
    electrode_color : str
        Color for electrodes (default 'dimgray').
    electrode_size : float
        Size of electrode markers (default 15.0).
    brain_alpha : float
        Brain surface transparency (default 0.8, will be reduced if to_surface=False).
    view : str
        View angle (default 'lateral').
    distance : float
        Camera distance (default 350).
    """
    # Adjust brain alpha if not projecting to surface
    if not to_surface:
        brain_alpha = min(brain_alpha, 0.4)  # Make brain more transparent
    
    has_electrodes = positions_fsaverage is not None and len(positions_fsaverage) > 0
    
    if has_electrodes:
        # Split by hemisphere (MNI: x < 0 = left, x > 0 = right)
        lh_mask = positions_fsaverage[:, 0] < 0
        rh_mask = positions_fsaverage[:, 0] > 0
        
        lh_coords_mm = positions_fsaverage[lh_mask]
        rh_coords_mm = positions_fsaverage[rh_mask]
    else:
        lh_coords_mm = np.empty((0, 3))
        rh_coords_mm = np.empty((0, 3))
    
    # Create brain objects
    lh_brain = Brain(
        subject, subjects_dir=subjects_dir, surf=surf,
        hemi="lh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=brain_alpha, size=(700, 700)
    )
    rh_brain = Brain(
        subject, subjects_dir=subjects_dir, surf=surf,
        hemi="rh", background="white", show=False,
        cortex=(0.9, 0.9, 0.9), alpha=brain_alpha, size=(700, 700)
    )
    _log_render_backend_once(lh_brain._renderer.plotter)

    # Map to surface if requested (with normal offset to prevent embedding)
    if has_electrodes and to_surface:
        lh_pts_m = _map_to_surface_nearest(
            lh_coords_mm, subjects_dir, subject, surf, "lh",
            offset_mm=electrode_offset_mm
        )
        rh_pts_m = _map_to_surface_nearest(
            rh_coords_mm, subjects_dir, subject, surf, "rh",
            offset_mm=electrode_offset_mm
        )
    else:
        # Convert mm to meters for PyVista
        lh_pts_m = lh_coords_mm / 1000.0
        rh_pts_m = rh_coords_mm / 1000.0

    # Enable depth peeling for correct transparency/occlusion handling
    for brain in (lh_brain, rh_brain):
        try:
            brain._renderer.plotter.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
        except Exception:
            pass  # Depth peeling may not be available on all systems

    # Add electrodes to left hemisphere
    if len(lh_pts_m) > 0:
        cloud_lh = pv.PolyData(lh_pts_m)
        lh_brain._renderer.plotter.add_mesh(
            cloud_lh,
            color=electrode_color,
            render_points_as_spheres=True,
            point_size=electrode_size,
            lighting=True,
            smooth_shading=True,
            opacity=1.0
        )
    
    # Add electrodes to right hemisphere
    if len(rh_pts_m) > 0:
        cloud_rh = pv.PolyData(rh_pts_m)
        rh_brain._renderer.plotter.add_mesh(
            cloud_rh,
            color=electrode_color,
            render_points_as_spheres=True,
            point_size=electrode_size,
            lighting=True,
            smooth_shading=True,
            opacity=1.0
        )
    
    # Set view and window size
    for brain in (lh_brain, rh_brain):
        brain.show_view(view=view, distance=distance)
        brain._renderer.plotter.window_size = [1400, 1400]
    
    # Screenshot and display
    ax_lh.imshow(lh_brain.screenshot(mode="rgb"))
    ax_lh.axis("off")
    ax_lh.set_title(f"Left Hemisphere (n={len(lh_pts_m)})", fontsize=12)
    
    ax_rh.imshow(rh_brain.screenshot(mode="rgb"))
    ax_rh.axis("off")
    ax_rh.set_title(f"Right Hemisphere (n={len(rh_pts_m)})", fontsize=12)
    
    # Clean up
    lh_brain.close()
    rh_brain.close()


# =============================================================================
# HGA Plotting utilities
# =============================================================================
def _lims_from_joint(a: np.ndarray, b: np.ndarray, percentiles: Tuple[float, float, float] = (10.0, 50.0, 95.0)) -> Tuple[float, float, float]:
    """
    Compute robust color limits from combined arrays.
    
    Parameters
    ----------
    a, b : np.ndarray
        Arrays to combine for computing limits.
    percentiles : tuple
        (min, mid, max) percentiles for computing limits.
        
    Returns
    -------
    tuple
        (vmin, vmid, vmax) color limits.
    """
    ab = np.concatenate([np.ravel(a), np.ravel(b)])
    ab = ab[np.isfinite(ab)]
    if ab.size == 0:
        return 0.0, 0.0, 0.0
    
    vmin = float(np.nanpercentile(ab, percentiles[0]))
    vmax = float(np.nanpercentile(ab, percentiles[-1]))
    if vmax < vmin:
        vmin, vmax = vmax, vmin
    if np.isclose(vmax, vmin):
        vmax = vmin + 1e-12
    
    if len(percentiles) >= 3:
        vmid = float(np.nanpercentile(ab, percentiles[1]))
    else:
        vmid = 0.5 * (vmin + vmax)
    
    return vmin, vmid, vmax


def _add_point_cloud(
    brain,
    pts_m: np.ndarray,
    vals: np.ndarray,
    clim: Tuple[float, float],
    cmap: str = 'OrRd',
    size_range: Tuple[float, float] = (10, 30),
    opacity_range: Tuple[float, float] = (0.3, 1.0),
    map_size: bool = True,
    map_opacity: bool = True,
    two_ways_cmap: bool = False,
    n_size_bins: int = 10,
):
    """
    Add a point cloud to brain with values mapped to color, size, and opacity.
    
    Parameters
    ----------
    brain : mne.viz.Brain
        The brain object to add points to.
    pts_m : np.ndarray
        Point coordinates in meters, shape (N, 3).
    vals : np.ndarray
        Values for each point, shape (N,).
    clim : tuple
        Color limits (vmin, vmax).
    cmap : str
        Colormap name (default 'OrRd').
    size_range : tuple
        (min_size, max_size) for size mapping.
    opacity_range : tuple
        (min_opacity, max_opacity) for opacity mapping.
    map_size : bool
        Whether to map values to size.
    map_opacity : bool
        Whether to map values to opacity.
    two_ways_cmap : bool
        Whether to use absolute values for size/opacity (for diverging colormaps).
    n_size_bins : int
        Number of size bins for rendering.
    """
    if len(pts_m) == 0 or len(vals) == 0:
        return []

    vmin, vmax = clim[0], clim[-1]
    
    # Normalize values for size and opacity mapping
    if two_ways_cmap:
        vals_for_mapping = np.abs(vals)
        map_vmin, map_vmax = 0, max(abs(vmin), abs(vmax))
    else:
        vals_for_mapping = vals
        map_vmin, map_vmax = vmin, vmax
    
    # Avoid division by zero
    if np.isclose(map_vmax, map_vmin):
        vals_normalized = np.ones_like(vals_for_mapping) * 0.5
    else:
        vals_normalized = (vals_for_mapping - map_vmin) / (map_vmax - map_vmin)
        vals_normalized = np.clip(vals_normalized, 0, 1)
    
    # Compute per-point sizes
    if map_size:
        sizes = size_range[0] + vals_normalized * (size_range[1] - size_range[0])
    else:
        sizes = np.full(len(vals), (size_range[0] + size_range[1]) / 2)
    
    # Compute per-point opacities
    if map_opacity:
        opacities = opacity_range[0] + vals_normalized * (opacity_range[1] - opacity_range[0])
    else:
        opacities = np.ones(len(vals))
    
    # Get colormap and normalize
    cmap_func = cm.get_cmap(cmap)
    if two_ways_cmap:
        norm = TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    else:
        norm = Normalize(vmin=vmin, vmax=vmax)
    
    # Compute RGBA colors with per-point opacity
    rgba_colors = cmap_func(norm(vals))
    rgba_colors[:, 3] = opacities
    
    # Enable depth peeling for correct transparency/occlusion handling
    try:
        brain._renderer.plotter.enable_depth_peeling(number_of_peels=8, occlusion_ratio=0.0)
    except Exception:
        pass  # Depth peeling may not be available on all systems
    
    # Add points in bins by size (PyVista doesn't support per-point size).
    # Collect and return the VTK actors so a persistent canvas can remove them
    # before drawing the next panel.
    size_bins = np.linspace(size_range[0], size_range[1], n_size_bins + 1)
    actors = []
    for i in range(n_size_bins):
        if i == n_size_bins - 1:
            mask = (sizes >= size_bins[i]) & (sizes <= size_bins[i + 1])
        else:
            mask = (sizes >= size_bins[i]) & (sizes < size_bins[i + 1])

        if not np.any(mask):
            continue

        bin_pts = pts_m[mask]
        bin_colors = rgba_colors[mask]
        bin_size = (size_bins[i] + size_bins[i + 1]) / 2

        cloud = pv.PolyData(bin_pts)

        actor = brain._renderer.plotter.add_mesh(
            cloud,
            render_points_as_spheres=True,
            point_size=bin_size,
            rgba=True,
            scalars=bin_colors,
            lighting=False,
            smooth_shading=False,
            show_scalar_bar=False,
            render=False,  # defer to the single screenshot render
        )
        actors.append(actor)
    return actors


def _compute_density_on_surface(
    surface_verts_mni_mm: np.ndarray,
    electrode_coords_mm: np.ndarray,
    electrode_values: np.ndarray,
    bandwidth: float = 15.0,
    max_distance: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute value-weighted Gaussian density on brain surface vertices.

    For each vertex within *max_distance* of at least one electrode, the
    density is the sum of electrode values weighted by a Gaussian kernel
    in Euclidean distance.

    Parameters
    ----------
    surface_verts_mni_mm : np.ndarray
        Surface vertex coordinates in MNI mm, shape ``(V, 3)``.
    electrode_coords_mm : np.ndarray
        Electrode coordinates in MNI mm, shape ``(E, 3)``.
    electrode_values : np.ndarray
        Scalar value per electrode, shape ``(E,)``.
    bandwidth : float
        Standard deviation of the Gaussian kernel in mm (default 15).
    max_distance : float
        Vertices further than this from *every* electrode are zeroed
        (default 30 mm).

    Returns
    -------
    density : np.ndarray
        Weighted density per vertex, shape ``(V,)``.
    mask : np.ndarray
        Boolean mask of vertices within range, shape ``(V,)``.
    """
    from scipy.spatial.distance import cdist

    distances = cdist(surface_verts_mni_mm, electrode_coords_mm)  # (V, E)
    min_dist = distances.min(axis=1)
    mask = min_dist < max_distance

    kernel = np.exp(-distances ** 2 / (2 * bandwidth ** 2))
    kernel[~mask] = 0.0
    density = kernel @ electrode_values  # weighted sum (reflects both intensity and count)
    density[~mask] = 0.0
    return density, mask


def _compute_hemisphere_density(
    hemi: str,
    electrode_coords_mm: np.ndarray,
    electrode_values: np.ndarray,
    subjects_dir: str,
    subject: str = "fsaverage",
    surf: str = "pial",
    bandwidth: float = 15.0,
    max_distance: float = 30.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the value-weighted Gaussian density on one hemisphere surface.

    Reads the FreeSurfer surface, converts its vertices to MNI mm, and
    delegates to :func:`_compute_density_on_surface`.  Shared by the
    rendering path (:func:`_add_density_layer`) and the dry-run range
    estimator (:func:`compute_density_range`) so both see identical values.

    Parameters
    ----------
    hemi : str
        ``'lh'`` or ``'rh'``.
    electrode_coords_mm : np.ndarray
        Electrode positions in MNI mm, shape ``(E, 3)``.
    electrode_values : np.ndarray
        Scalar value per electrode, shape ``(E,)``.
    subjects_dir : str
        FreeSurfer subjects directory.
    subject, surf : str
        FreeSurfer subject and surface names.
    bandwidth : float
        Gaussian kernel bandwidth in mm (default 15).
    max_distance : float
        Cut-off distance in mm (default 30).

    Returns
    -------
    density : np.ndarray
        Weighted density per vertex, shape ``(V,)``.
    mask : np.ndarray
        Boolean mask of vertices within range, shape ``(V,)``.
    """
    verts_m, faces = read_surface(
        os.path.join(subjects_dir, subject, "surf", f"{hemi}.{surf}")
    )
    n_verts = verts_m.shape[0]
    hemi_code = 0 if hemi == "lh" else 1
    verts_mni_mm = mne.vertex_to_mni(
        np.arange(n_verts, dtype=int), hemi_code, subject, subjects_dir
    )
    return _compute_density_on_surface(
        verts_mni_mm, electrode_coords_mm, electrode_values,
        bandwidth=bandwidth, max_distance=max_distance,
    )


def compute_density_range(
    positions_fsaverage: np.ndarray,
    values: np.ndarray,
    subjects_dir: str,
    subject: str = "fsaverage",
    surf: str = "pial",
    bandwidth: float = 15.0,
    max_distance: float = 30.0,
    two_ways_cmap: bool = False,
    percentiles: Optional[Tuple[float, float]] = None,
) -> Dict[str, Optional[Tuple[float, float]]]:
    """
    Compute the density value range for a brain plot *without rendering*.

    Mirrors exactly the density computation done by :func:`plot_hga_brain`
    (split by hemisphere, same kernel, same valid-vertex selection), but
    skips creating any :class:`~mne.viz.Brain` object or screenshot.  Use
    this to discover a sensible ``density_clim`` before drawing, instead of
    tweaking it by trial and error.

    Parameters
    ----------
    positions_fsaverage : np.ndarray
        Electrode positions in fsaverage MRI space (mm), shape ``(N, 3)``.
    values : np.ndarray
        Scalar value per electrode, shape ``(N,)``.
    subjects_dir : str
        FreeSurfer subjects directory.
    subject, surf : str
        FreeSurfer subject and surface names (must match the plot call).
    bandwidth : float
        Gaussian kernel bandwidth in mm (``density_bandwidth`` in the
        plot call, default 15).
    max_distance : float
        Cut-off distance in mm (``density_max_distance`` in the plot call,
        default 30).
    two_ways_cmap : bool
        If ``True``, the ``overall`` range is made symmetric about zero,
        matching how the rendering path treats diverging colormaps.
    percentiles : tuple of float, optional
        ``(low, high)`` percentiles in ``[0, 100]`` used as the range
        bounds instead of the raw min / max.  E.g. ``(5, 95)`` clips the
        bottom and top 5% of vertex densities -- a robust ``density_clim``
        that ignores a handful of hot/cold vertices.  Per-hemisphere bounds
        use that hemisphere's own density distribution; the ``'overall'``
        bounds use the pooled distribution across both hemispheres (so it is
        a true cross-hemisphere percentile, not a combination of the two
        per-hemisphere percentiles).  ``None`` (default) keeps the raw
        min / max behaviour.

    Returns
    -------
    dict
        Mapping with keys ``'lh'``, ``'rh'`` (each a ``(vmin, vmax)`` tuple
        or ``None`` when that hemisphere has no in-range density), and
        ``'overall'`` -- the combined ``(vmin, vmax)`` spanning both
        hemispheres (symmetric about zero if *two_ways_cmap*), suitable to
        pass straight back as ``density_clim``.  ``'overall'`` is ``None``
        only when both hemispheres are empty.  When *percentiles* is given,
        every bound is the corresponding percentile rather than the min/max.
    """
    result: Dict[str, Optional[Tuple[float, float]]] = {
        "lh": None, "rh": None, "overall": None,
    }
    if positions_fsaverage is None or len(positions_fsaverage) == 0:
        return result

    if percentiles is not None:
        lo, hi = percentiles

        def _bounds(arr: np.ndarray) -> Tuple[float, float]:
            return (
                float(np.percentile(arr, lo)),
                float(np.percentile(arr, hi)),
            )
    else:
        def _bounds(arr: np.ndarray) -> Tuple[float, float]:
            return float(arr.min()), float(arr.max())

    hemi_masks = (
        ("lh", positions_fsaverage[:, 0] < 0),
        ("rh", positions_fsaverage[:, 0] > 0),
    )
    pooled: List[np.ndarray] = []
    for hemi, hemi_mask in hemi_masks:
        coords = positions_fsaverage[hemi_mask]
        vals = values[hemi_mask]
        if len(coords) == 0:
            continue
        density, in_range = _compute_hemisphere_density(
            hemi, coords, vals, subjects_dir,
            subject=subject, surf=surf,
            bandwidth=bandwidth, max_distance=max_distance,
        )
        valid = density[in_range & (density != 0)]
        if len(valid) == 0:
            continue
        result[hemi] = _bounds(valid)
        pooled.append(valid)

    if pooled:
        vmin, vmax = _bounds(np.concatenate(pooled))
        if two_ways_cmap:
            mx = max(abs(vmin), abs(vmax))
            vmin, vmax = -mx, mx
        result["overall"] = (vmin, vmax)
    return result


def _add_density_layer(
    brain,
    hemi: str,
    electrode_coords_mm: np.ndarray,
    electrode_values: np.ndarray,
    subjects_dir: str,
    subject: str = "fsaverage",
    surf: str = "pial",
    cmap: str = "OrRd",
    clim: Optional[Tuple[float, float]] = None,
    two_ways_cmap: bool = False,
    density_alpha: float = 0.8,
    bandwidth: float = 15.0,
    max_distance: float = 30.0,
    density_clim: Optional[Tuple[float, float]] = None,
):
    """
    Add a smooth density overlay to an MNE Brain object.

    Parameters
    ----------
    brain : mne.viz.Brain
        Brain object to add data to.
    hemi : str
        ``'lh'`` or ``'rh'``.
    electrode_coords_mm : np.ndarray
        Electrode positions in MNI mm, shape ``(E, 3)``.
    electrode_values : np.ndarray
        Scalar value per electrode, shape ``(E,)``.
    subjects_dir : str
        FreeSurfer subjects directory.
    subject, surf : str
        FreeSurfer subject and surface names.
    cmap : str
        Colormap applied to density.
    clim : tuple, optional
        ``(vmin, vmax)`` for the density layer.
    two_ways_cmap : bool
        If ``True``, symmetric limits centred on 0.
    density_alpha : float
        Opacity of the density overlay (default 0.8).
    bandwidth : float
        Gaussian kernel bandwidth in mm (default 15).
    max_distance : float
        Cut-off distance in mm (default 30).
    """
    if len(electrode_coords_mm) == 0:
        return

    # Cached vertex positions in MNI mm (per subject/surf/hemi)
    verts_mni_mm = _get_surface_cache(subjects_dir, subject, surf, hemi)['verts_mni_mm']

    density, mask = _compute_density_on_surface(
        verts_mni_mm, electrode_coords_mm, electrode_values,
        bandwidth=bandwidth, max_distance=max_distance,
    )

    if not np.any(mask):
        return

    # Determine colour limits
    valid = density[mask & (density != 0)]
    if len(valid) == 0:
        return

    if density_clim is not None:
        fmin, fmax = density_clim
    else:
        fmin, fmax = float(valid.min()), float(valid.max())
        if two_ways_cmap:
            mx = max(abs(fmin), abs(fmax))
            fmin, fmax = -mx, mx
        import logging
        logging.getLogger(__name__).info(
            "density %s auto-range: [%.4f, %.4f]", hemi, fmin, fmax
        )

    fmid = (fmin + fmax) / 2.0

    brain.add_data(
        density, hemi=hemi, colormap=cmap,
        alpha=density_alpha, colorbar=False,
        transparent=True,
        fmin=fmin, fmid=fmid, fmax=fmax,
    )


# ── Persistent Brain canvas cache ───────────────────────────────────────────
# Constructing an mne.viz.Brain loads and tessellates the pial into VTK and sets
# up an off-screen render window — the dominant per-panel cost, previously paid
# twice (lh+rh) for every phase x condition x view panel. We build each Brain
# once per (subject, surf, hemi, alpha, size) and, between panels, clear only the
# transient electrode actors (plotter.remove_actor) and density layer
# (brain.remove_data). Cortex, camera presets and lighting are untouched, so the
# rendered image is identical to rebuilding the Brain every call.
class _BrainCanvas:
    """A reusable mne.viz.Brain for one (subject, surf, hemi)."""

    def __init__(self, subjects_dir, subject, surf, hemi, brain_alpha, size):
        self.brain = Brain(
            subject, subjects_dir=subjects_dir, surf=surf,
            hemi=hemi, background="white", show=False,
            cortex=(0.9, 0.9, 0.9), alpha=brain_alpha, size=size,
        )
        # Fix the render window to the final screenshot size once, up front:
        # resizing a live (already-rendered) window later forces a full render.
        self.brain._renderer.plotter.window_size = [1400, 1400]
        self._point_actors = []
        self._has_data = False

    @property
    def plotter(self):
        return self.brain._renderer.plotter

    def clear_transient(self):
        """Remove the previous panel's electrode actors and density layer.

        All ops use render=False: the window is already realized, so every
        default render=True call would force a full (software) re-render — the
        difference between ~5 s and ~60 s per reused panel.
        """
        for actor in self._point_actors:
            try:
                self.plotter.remove_actor(actor, render=False)
            except Exception:
                pass
        self._point_actors = []
        if self._has_data:
            try:
                # Brain.remove_data() hardcodes render=True; call the underlying
                # _remove with render=False to avoid the extra render.
                self.brain._remove("data", render=False)
            except Exception:
                pass
            self._has_data = False

    def track_point_actors(self, actors):
        if actors:
            self._point_actors.extend(a for a in actors if a is not None)

    def mark_has_data(self):
        self._has_data = True


_BRAIN_CANVAS_CACHE: Dict[tuple, _BrainCanvas] = {}


def _get_brain_canvas(subjects_dir, subject, surf, hemi, brain_alpha, size):
    """Return a cleared, reusable Brain canvas for (subject, surf, hemi)."""
    key = (os.path.abspath(subjects_dir), subject, surf, hemi,
           float(brain_alpha), tuple(size))
    canvas = _BRAIN_CANVAS_CACHE.get(key)
    if canvas is None:
        canvas = _BrainCanvas(subjects_dir, subject, surf, hemi, brain_alpha, size)
        _BRAIN_CANVAS_CACHE[key] = canvas
    else:
        canvas.clear_transient()  # drop the previous panel's electrodes/density
    return canvas


def reset_brain_canvases():
    """Close and drop all cached Brain canvases (call when done with a batch of
    figures to free the off-screen render windows)."""
    for canvas in _BRAIN_CANVAS_CACHE.values():
        try:
            canvas.brain.close()
        except Exception:
            pass
    _BRAIN_CANVAS_CACHE.clear()


def free_render_memory():
    """Aggressively free render memory in long render loops.

    Closes the cached point canvases AND all pyvista render windows -- crucially
    the fresh Brains created for density frames, which pyvista keeps in a global
    registry that ``gc`` cannot reclaim, so they otherwise accumulate across a
    video and OOM. Then forces a GC. Safe to call between frames/videos.
    """
    import gc as _gc
    reset_brain_canvases()
    try:
        pv.close_all()
    except Exception:
        pass
    _gc.collect()


def plot_hga_brain(
    positions_fsaverage: np.ndarray,
    values: np.ndarray,
    subjects_dir: str,
    ax_lh,
    ax_rh,
    ax_cbar=None,
    subject: str = "fsaverage",
    surf: str = "pial",
    to_surface: bool = True,
    electrode_offset_mm: float = 2.0,
    cmap: str = "OrRd",
    clim: Optional[Tuple[float, float]] = None,
    percentiles: Tuple[float, float, float] = (5.0, 50.0, 95.0),
    two_ways_cmap: bool = False,
    size_range: Tuple[float, float] = (10, 30),
    opacity_range: Tuple[float, float] = (0.3, 1.0),
    map_size: bool = True,
    map_opacity: bool = True,
    brain_alpha: float = 0.8,
    view: str = "lateral",
    distance: float = 350,
    cbar_label: str = "HGA",
    show_titles: bool = True,
    render_mode: str = "points",
    density_bandwidth: float = 15.0,
    density_max_distance: float = 30.0,
    density_alpha: float = 0.8,
    density_clim: Optional[Tuple[float, float]] = None,
    decimate_target: Optional[int] = None,
):
    """
    Plot HGA values on brain surface with color, size, and opacity mapping.
    
    Parameters
    ----------
    positions_fsaverage : np.ndarray
        Electrode positions in fsaverage MRI space (mm), shape (N, 3).
    values : np.ndarray
        HGA values for each electrode, shape (N,).
    subjects_dir : str
        FreeSurfer subjects directory.
    ax_lh, ax_rh : matplotlib.axes.Axes
        Axes for left and right hemisphere plots.
    ax_cbar : matplotlib.axes.Axes, optional
        Axes for colorbar. If None, no colorbar is drawn.
    subject : str
        FreeSurfer subject name (default 'fsaverage').
    surf : str
        Surface to plot (default 'pial').
    to_surface : bool
        If True, project electrodes to nearest surface vertex.
    electrode_offset_mm : float
        Offset distance along surface normal in mm (default 2.0).
        Positive values move electrodes outward from the brain surface,
        preventing them from being embedded in the surface. Only applies
        when to_surface=True.
    cmap : str
        Colormap name (default 'OrRd').
    clim : tuple, optional
        Color limits (vmin, vmax). If None, computed from data using percentiles.
    percentiles : tuple
        Percentiles for computing color limits if clim is None.
    two_ways_cmap : bool
        If True, use symmetric limits around zero for diverging colormaps.
    size_range : tuple
        (min_size, max_size) for size mapping.
    opacity_range : tuple
        (min_opacity, max_opacity) for opacity mapping.
    map_size : bool
        Whether to map values to electrode size.
    map_opacity : bool
        Whether to map values to electrode opacity.
    brain_alpha : float
        Brain surface transparency.
    view : str
        View angle (default 'lateral').
    distance : float
        Camera distance.
    cbar_label : str
        Label for colorbar.
    show_titles : bool
        Whether to show hemisphere titles with electrode counts.
    render_mode : str
        ``'points'`` (default) – electrode dots only;
        ``'density'`` – smooth Gaussian density overlay only;
        ``'both'`` – density layer behind electrode dots.
    density_bandwidth : float
        Gaussian kernel bandwidth in mm for density (default 15).
    density_max_distance : float
        Cut-off distance in mm for density layer (default 30).
    density_alpha : float
        Opacity of the density overlay (default 0.8).
    """
    show_density = render_mode in ('density', 'both')
    show_points = render_mode in ('points', 'both')

    has_electrodes = positions_fsaverage is not None and len(positions_fsaverage) > 0
    
    if has_electrodes:
        # Split by hemisphere
        lh_mask = positions_fsaverage[:, 0] < 0
        rh_mask = positions_fsaverage[:, 0] > 0
        
        lh_coords_mm = positions_fsaverage[lh_mask]
        rh_coords_mm = positions_fsaverage[rh_mask]
        lh_vals = values[lh_mask]
        rh_vals = values[rh_mask]
        
        # Compute color limits
        if clim is None:
            clim = _lims_from_joint(lh_vals, rh_vals, percentiles)
            clim = (clim[0], clim[-1])  # (vmin, vmax)
        
        if two_ways_cmap:
            max_abs = max(abs(clim[0]), abs(clim[-1]))
            clim = (-max_abs, max_abs)
    else:
        if clim is None:
            clim = (0, 1)
        if two_ways_cmap:
            max_abs = max(abs(clim[0]), abs(clim[-1]))
            clim = (-max_abs, max_abs)
    
    # Cortex may be decimated for speed (display only). Electrode projection and
    # density below still use the full-resolution `subjects_dir`.
    target = decimate_target if decimate_target is not None else _DECIMATE_TARGET
    cortex_dir = _get_decimated_subjects_dir(subjects_dir, subject, surf, target)

    # An mne add_data density layer cannot be reliably removed and re-added on a
    # reused canvas, so density modes get a FRESH Brain per call (closed at the
    # end). Points-only modes reuse the fast cached canvas.
    use_canvas = not show_density
    if use_canvas:
        lh_canvas = _get_brain_canvas(cortex_dir, subject, surf, "lh", brain_alpha, (700, 700))
        rh_canvas = _get_brain_canvas(cortex_dir, subject, surf, "rh", brain_alpha, (700, 700))
        lh_brain, rh_brain = lh_canvas.brain, rh_canvas.brain
    else:
        lh_canvas = rh_canvas = None
        lh_brain = Brain(subject, subjects_dir=cortex_dir, surf=surf, hemi="lh",
                         background="white", show=False, cortex=(0.9, 0.9, 0.9),
                         alpha=brain_alpha, size=(1400, 1400))
        rh_brain = Brain(subject, subjects_dir=cortex_dir, surf=surf, hemi="rh",
                         background="white", show=False, cortex=(0.9, 0.9, 0.9),
                         alpha=brain_alpha, size=(1400, 1400))
    _log_render_backend_once(lh_brain._renderer.plotter)

    if has_electrodes:
        # --- Density layer (behind points) ---
        if show_density:
            density_kw = dict(
                subjects_dir=subjects_dir,
                subject=subject,
                surf=surf,
                cmap=cmap,
                clim=clim,
                two_ways_cmap=two_ways_cmap,
                density_alpha=density_alpha,
                bandwidth=density_bandwidth,
                max_distance=density_max_distance,
                density_clim=density_clim,
            )
            _add_density_layer(lh_brain, "lh", lh_coords_mm, lh_vals, **density_kw)
            _add_density_layer(rh_brain, "rh", rh_coords_mm, rh_vals, **density_kw)

        # --- Point layer ---
        if show_points:
            if to_surface:
                lh_pts_m = _map_to_surface_nearest(
                    lh_coords_mm, subjects_dir, subject, surf, "lh",
                    offset_mm=electrode_offset_mm
                )
                rh_pts_m = _map_to_surface_nearest(
                    rh_coords_mm, subjects_dir, subject, surf, "rh",
                    offset_mm=electrode_offset_mm
                )
            else:
                lh_pts_m = lh_coords_mm / 1000.0
                rh_pts_m = rh_coords_mm / 1000.0

            point_kwargs = dict(
                cmap=cmap,
                size_range=size_range,
                opacity_range=opacity_range,
                map_size=map_size,
                map_opacity=map_opacity,
                two_ways_cmap=two_ways_cmap,
            )
            actors_lh = _add_point_cloud(lh_brain, lh_pts_m, lh_vals, clim, **point_kwargs)
            actors_rh = _add_point_cloud(rh_brain, rh_pts_m, rh_vals, clim, **point_kwargs)
            if use_canvas:  # fresh (density/both) brains are closed, not tracked
                lh_canvas.track_point_actors(actors_lh)
                rh_canvas.track_point_actors(actors_rh)
    
    # Set camera view (window size is fixed once at canvas creation)
    for brain in (lh_brain, rh_brain):
        brain.show_view(view=view, distance=distance)

    # Screenshot and display
    n_lh = int(lh_mask.sum()) if has_electrodes else 0
    n_rh = int(rh_mask.sum()) if has_electrodes else 0

    ax_lh.imshow(lh_brain.screenshot(mode="rgb"))
    ax_lh.axis("off")
    if show_titles:
        ax_lh.set_title(f"Left Hemisphere (n={n_lh})", fontsize=12)
    
    ax_rh.imshow(rh_brain.screenshot(mode="rgb"))
    ax_rh.axis("off")
    if show_titles:
        ax_rh.set_title(f"Right Hemisphere (n={n_rh})", fontsize=12)
    
    # Colorbar
    if ax_cbar is not None:
        # In pure density mode the surface is coloured by the density field
        # (density_clim), not the electrode values, so the colorbar must reflect
        # the density scale. Otherwise (points / both) use the electrode clim.
        if show_density and not show_points and density_clim is not None:
            cbar_clim = density_clim
        else:
            cbar_clim = clim
        if two_ways_cmap:
            norm = TwoSlopeNorm(vmin=cbar_clim[0], vcenter=0, vmax=cbar_clim[-1])
        else:
            norm = Normalize(vmin=cbar_clim[0], vmax=cbar_clim[-1])

        sm = ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        
        cbar = plt.colorbar(sm, cax=ax_cbar, orientation='vertical')
        cbar.set_label(cbar_label, fontsize=12)
        cbar.ax.tick_params(labelsize=10)
        cbar.formatter = ticker.FormatStrFormatter('%.2f')
        cbar.update_ticks()
    
    # Fresh (density) brains must be closed; cached point canvases persist and are
    # freed by reset_brain_canvases().
    if not use_canvas:
        lh_brain.close()
        rh_brain.close()

    return clim
