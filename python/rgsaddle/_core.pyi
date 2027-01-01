"""rgsaddle nanobind surface: status mapping and the ASE image callback."""

from collections.abc import Callable
from typing import Annotated

import numpy
import numpy.typing
from numpy.typing import NDArray


def version() -> str:
    """Package version string."""

RGSADDLE_FORCE_L2: int = 0

RGSADDLE_FORCE_LINF: int = 1

RGSADDLE_STATUS_NO_SADDLE: int = 2

RGSADDLE_SEARCH_END_SEARCHING: int = 0

RGSADDLE_SEARCH_END_SADDLE: int = 1

RGSADDLE_SEARCH_END_NO_SADDLE: int = 2

RGSADDLE_SEARCH_END_UNSETTLED: int = 3

RGSADDLE_SEARCH_END_UNFINISHED: int = 4

RGSADDLE_SEARCH_END_UNCHECKED: int = 5

RGSADDLE_FORCE_MAX_ATOM: int = 2

RGSADDLE_FORCE_MW_L2: int = 3

RGSADDLE_MINMODE_DIMER: int = 0

RGSADDLE_MINMODE_LANCZOS: int = 1

RGSADDLE_IRC_GS2: int = 0

RGSADDLE_IRC_MOROKUMA: int = 1

RGSADDLE_IRC_SELLA_SPHERE: int = 2

class NumericalError(ArithmeticError):
    pass

class ClaimSlot:
    def __init__(self) -> None: ...

    def __enter__(self) -> ClaimSlot:
        """Claim SurfaceAdapter until __exit__."""

    def __exit__(self, exc_type: object | None, exc_value: object | None, traceback: object | None) -> bool:
        """Release the claim. Exceptions propagate."""

def last_error() -> str:
    """
    Thread-local slot reserved for the C ABI last-error text. Returns an empty string unless an error text was set. raise_status reads it and then clears it.
    """

THERMODYNAMIC_DERIVATIVE: str = 'potential.full_minus_harmonic'

def hyperplane_thermodynamic_integration(sampler: Callable[..., numpy.typing.NDArray[numpy.float64]], point: numpy.typing.NDArray[numpy.float64], normal: numpy.typing.NDArray[numpy.float64], thermal: float = 0.02585, nodes: int = 8, thermalize: int = 500, stride: int = 5, samples: int = 2000, blocks: int = 20, seed: int = 1) -> tuple[float, float, int]:
    """
    Fixed-plane lambda TI through a Python sampler. The callback receives point, normal, lambda, thermal, seed, thermalize, stride and samples, and returns float64 C-contiguous V_full - V_harmonic observations. The integration runs in the rgflux library that RGFLUX_LIBRARY names, and RuntimeError says why when none can be loaded.
    """

class StencilReport:
    @property
    def status(self) -> int:
        """
        0 while running, 1 when converged, 2 when a saddle search has ended at a minimum.
        """

    @property
    def max_force(self) -> float:
        """Maximum absolute force component at the step."""

    @property
    def curvature(self) -> float:
        """Curvature along the mode. NaN for a minimiser."""

    @property
    def iteration(self) -> int:
        """Steps taken."""

    @property
    def evaluations(self) -> int:
        """Surface evaluations in this call."""

    def converged(self) -> bool:
        """True when status is converged."""

class Stencil:
    @staticmethod
    def point(x: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', writable=False)], preset: str = 'dimer', mode: object | None = None, dr: float = 0.001, force_tol: float = 0.001, max_move: float = 0.2, rotation_tol: float = 0.0001, max_rotations: int = 20, krylov_dim: int = 12, threads: int = 1, art_threshold: float = -0.01, art_push: int = 3) -> Stencil:
        """
        Point search. dimer and lanczos follow MinModeSession. art pushes along the seed with perpendicular relaxation, starts Lanczos at art_push (default 3), and activates below art_threshold (default -0.01), matching ArtNConfig. The dimer keeps its Polak-Ribiere rotation history across translations. rotation_angle_tol is the Rust default of five degrees and is not a Python argument, so the dimer stops on that angle or on rotation_tol without inferring the classic torque window. At rotation_tol 1e-4 and looser, lanczos also stops at two Krylov vectors once the Ritz residual divided by the absolute Ritz value is under 1. A curvature that is not negative steps by max_move along the mode. Band preset names raise ValueError.
        """

    @staticmethod
    def band(x: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', writable=False)], preset: str = 'ci-neb') -> None:
        """Band presets are not implemented and raise ValueError."""

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> StencilReport:
        """
        One step. surface(x) returns (energy, gradient) with x shaped (rows, dof).
        """

    def run(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], max_steps: int) -> StencilReport:
        """Loop of step until convergence or max_steps."""

    def positions(self) -> NDArray[numpy.float64]:
        """Copy of the current position."""

    def mode(self) -> numpy.typing.NDArray[numpy.float64] | None:
        """Copy of the mode, or None for a minimiser."""

    def curvature(self) -> float:
        """Curvature along the mode."""

class ConnectReport:
    @property
    def position(self) -> NDArray[numpy.float64]:
        """Copy of the returned geometry."""

    @property
    def energy(self) -> float:
        """Energy at that geometry."""

    @property
    def force_norm(self) -> float:
        """Euclidean norm of the Cartesian gradient."""

    @property
    def kind(self) -> str:
        """
        s for an accepted saddle, u for an upper bound, f when a segment could not be split.
        """

    @property
    def hessian_index(self) -> int:
        """
        Negative eigenvalues of the rigid-projected Hessian, or -1 when it was not computed.
        """

    @property
    def evaluations(self) -> int:
        """Surface evaluations, including a Hessian that decided acceptance."""

def connect(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], left: numpy.typing.NDArray[numpy.float64], right: numpy.typing.NDArray[numpy.float64], force_tol: float = 0.001, max_calls: int = 250000, quench_nodes: bool = True) -> ConnectReport:
    """
    Double-ended connect. surface(x) returns (energy, gradient) for one image shaped (1, 3N).
    """

class AutonebReport:
    @property
    def status(self) -> int:
        """1 when the last stage converged, otherwise 0."""

    @property
    def max_force(self) -> float:
        """Largest force component of the last stage."""

    @property
    def ci_index(self) -> int:
        """Climbing image, or -1."""

    @property
    def surface_rows(self) -> int:
        """Rows passed to the surface. One row is one force call."""

    @property
    def n_images(self) -> int:
        """Images in the finished band, endpoints included."""

    @property
    def iteration(self) -> int:
        """Steps of the last stage."""

    @property
    def positions(self) -> NDArray[numpy.float64]:
        """Copy of the finished band, shaped (n_images, 3N)."""

def autoneb_run(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], positions: numpy.typing.NDArray[numpy.float64], k: float = 0.1, climb: bool = True, n_simul: int = 3, n_max: int = 7, force_tol: float = 0.025, local_force_tol: float = 0.025, local_max_steps: int = 10000, climb_max_steps: int = 10000, projection: str = 'neb', tangent: str = 'improved', remove_translation: bool = False, space_energy_ratio: float = 0.5, max_move: float = 0.2, idpp: bool = False, cell: numpy.typing.NDArray[numpy.float64] | None = None, fixed: numpy.typing.NDArray[numpy.uint8] | None = None) -> AutonebReport:
    """
    Run AutoNEB to completion (ABI minor 68). positions is (n_init >= 2, 3N). surface(x) receives (rows, 3N) and returns (energies, gradients). One row is one force call. The search stays on the calling thread.
    """

class SessionReport:
    @property
    def status(self) -> int:
        """0 while running, 1 when converged."""

    @property
    def max_force(self) -> float:
        """Largest force component, or NaN for an estimate."""

    @property
    def curvature(self) -> float:
        """Curvature along the mode; 0 on a band step."""

    @property
    def iteration(self) -> int:
        """Steps taken."""

    @property
    def evaluations(self) -> int:
        """Surface evaluations in this call."""

    @property
    def ci_index(self) -> int:
        """Climbing image, or -1."""

    @property
    def rotations(self) -> int:
        """Dimer rotations or Lanczos actions."""

    @property
    def saddle_index(self) -> int:
        """Saddle index certified at the session's current position, or -1."""

class SaddleIndex:
    @property
    def certified(self) -> bool:
        """
        True when a certificate holds for the current point; otherwise the counts are the session's.
        """

    @property
    def index(self) -> int:
        """Curvatures under -negative_tol; 1 for a first-order saddle."""

    @property
    def converged(self) -> bool:
        """
        The index is settled; false when max_actions ran out first and it is a lower bound.
        """

    @property
    def curvatures(self) -> NDArray[numpy.float64]:
        """Lowest curvatures resolved, ascending, energy per length squared."""

    @property
    def evaluations(self) -> int:
        """Surface evaluations of this certificate."""

    @property
    def total_evaluations(self) -> int:
        """
        Surface evaluations of every certificate and escape push of the session.
        """

    @property
    def escapes(self) -> int:
        """Escape pushes of the session."""

def saddle_index(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], x: numpy.typing.NDArray[numpy.float64], gradient: numpy.typing.NDArray[numpy.float64] | None = None, mode: numpy.typing.NDArray[numpy.float64] | None = None, fixed: numpy.typing.NDArray[numpy.uint8] | None = None, lowest: int = 4, max_actions: int = 100, dr: float = 0.001, residual_tol: float = 0.01, negative_tol: float = 0.001) -> SaddleIndex:
    """
    Saddle index of x (ABI minor 40): the lowest curvatures on the free coordinates by block Lanczos on forward-difference Hessian actions, each one surface call. surface(x) is one image shaped (1, 3N). gradient at x saves one call; mode seeds the space; fixed is one uint8 per atom, 1 for a fixed atom.
    """

class VineyardReport:
    @property
    def prefactor_hz(self) -> float:
        """Harmonic transition-state prefactor in s^-1 (Hz)."""

    @property
    def nu0_thz(self) -> float:
        """Harmonic transition-state prefactor in THz."""

    @property
    def unstable_eigenvalue(self) -> float:
        """Single negative mass-weighted eigenvalue at the saddle in eV/(u A^2)."""

    @property
    def n_min_modes(self) -> int:
        """Number of positive modes retained at the minimum."""

    @property
    def n_saddle_modes(self) -> int:
        """Number of positive modes retained at the saddle."""

    @property
    def evaluations(self) -> int:
        """Surface gradient evaluations consumed."""

def atomic_mass(element: int | str) -> float:
    """
    Standard atomic mass in amu by atomic number (1..118) or IUPAC element symbol.
    """

def vineyard_prefactor_fd(surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], x_min: numpy.typing.NDArray[numpy.float64], x_saddle: numpy.typing.NDArray[numpy.float64], atom_masses: numpy.typing.NDArray[numpy.float64], step: float = 0.01, difference: str = 'central', positive_tol: float = 1e-08, negative_tol: float = 0.0001) -> VineyardReport:
    """
    Harmonic Vineyard prefactor from mass-weighted finite-difference Hessians on surface at x_min and x_saddle.
    """

def project_band(positions: numpy.typing.NDArray[numpy.float64], energies: numpy.typing.NDArray[numpy.float64], gradients: numpy.typing.NDArray[numpy.float64], k: float = 0.1, climb: bool = False, projection: str = 'neb', tangent: str = 'improved', remove_translation: bool = False, force_tol: float = 0.001, fixed: numpy.typing.NDArray[numpy.uint8] | None = None, spring_ks: numpy.typing.NDArray[numpy.float64] | None = None, cell: numpy.typing.NDArray[numpy.float64] | None = None) -> tuple[numpy.typing.NDArray[numpy.float64], int]:
    """
    Project an evaluated band. Returns (forces, ci_index). forces is flat, one row per image including zero endpoints, in the ASE force convention. climb selects the interior image by the endpoint-slope rule on this call; a higher endpoint that slopes into the band does not climb. Units are the caller's. k is energy per length squared. spring_ks, when given, is one constant per spring (length images - 1) and replaces k. cell is the 3x3 row-major lattice; a zero row is not wrapped. fixed is one uint8 per atom, 1 for a fixed atom (ABI minor 39): its force rows are zero, tangents and springs use the free atoms, and the mean force stays. The endpoints must agree on every fixed atom. tangent 'spline' (ABI minor 70) uses the not-a-knot cubic through the images: the unit dx/ds and the curvature spring 0.5 (k_prev + k_next) / n_images^2 * (d2x/ds2 . t) t. The chord projection is not applied.
    """

def dyneb_mask(positions: numpy.typing.NDArray[numpy.float64], energies: numpy.typing.NDArray[numpy.float64], forces: numpy.typing.NDArray[numpy.float64], fmax: float, scale_fmax: float) -> tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.uint8]]:
    """
    ASE 3.29 DyNEB mask on a whole band (image-major positions, energies and projected forces). Returns (forces, frozen). An interior image whose largest per-atom force norm is strictly below fmax * (1 + distance * scale_fmax) is zeroed, except the highest-energy image. frozen is one uint8 per image, 1 when the optimizer would leave it in place.
    """

def idpp_path(reactant: numpy.typing.NDArray[numpy.float64], product: numpy.typing.NDArray[numpy.float64], n_images: int, cell: numpy.typing.NDArray[numpy.float64] | None = None, max_iterations: int = 5000, grad_tol: float = 0.001, max_move: float = 0.1) -> numpy.typing.NDArray[numpy.float64]:
    """
    Image-dependent pair-potential path, endpoints included, shape (n_images, 3N). Interior images are relaxed toward linearly interpolated minimum-image pair distances by L-BFGS. cell is a 3x3 row-major lattice, or None in free space. No surface is evaluated.
    """

def reparametrize(positions: numpy.typing.NDArray[numpy.float64], scheme: str = 'linear', anchor: int | None = None, cell: numpy.typing.NDArray[numpy.float64] | None = None) -> numpy.typing.NDArray[numpy.float64]:
    """
    Place the interior images of a band at equal arc length and return the new band. scheme 'linear' places them on the polyline; 'not-a-knot' (or 'spline') on the not-a-knot cubic spline through the images in their arc length (E, Ren and Vanden-Eijnden 2007). The first and last rows, and an interior anchor, do not move. cell is the 3x3 row-major cell; the chords are then minimum images. No surface is evaluated.
    """

def spline_resample(positions: numpy.typing.NDArray[numpy.float64], cell: numpy.typing.NDArray[numpy.float64] | None = None) -> numpy.typing.NDArray[numpy.float64]:
    """
    Place interior images at equal steps of the normalized cumulative chord length and return the new band (ABI minor 70). The curve is the not-a-knot cubic through the Cartesian images, the redistribution of ASE NEB method 'string' with the identity preconditioner. The first and last rows do not move. cell is the 3x3 row-major cell; the chords are then minimum images. No surface is evaluated.
    """

def halve_raised_energy(previous: float, trial: float, step: float) -> tuple[bool, float]:
    """
    Compare a trial energy with the energy before the step. Returns (raised, new_step). A trial more than 1e-4 above previous halves step. No surface is evaluated.
    """

def trust_update(radius: float, predicted: float, actual: float, step_norm: float, sigma_inc: float, sigma_dec: float, rho_inc: float, rho_dec: float, delta_min: float) -> float:
    """
    Trust radius from a predicted energy change and the change that occurred. actual is the trial energy minus the energy before the step. A prediction below 1e-14 in absolute value returns radius. The remaining arguments are the Sella schedule. No surface is evaluated.
    """

class MinMode:
    def __init__(self, x: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], mode: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], kind: str = 'dimer', dr: float = 0.001, force_tol: float = 0.001, max_move: float = 0.2, rotation_tol: float = 0.0001, max_rotations: int = 20, krylov_dim: int = 12, rotation_stop_length: float = 0.0, method: str = 'lbfgs', fire_variant: str = 'rgmin') -> None:
        """
        Dimer or Lanczos minimum-mode session. method is lbfgs (default) or fire. fire_variant is rgmin (default) or guenole2020, and guenole2020 needs method='fire'. Lengths are the caller's. A positive rotation_stop_length stops a rotation once |C| * rotation_stop_length * |sin w| is at most force_tol (Kastner and Sherwood 2008); 0 turns that stop off.
        """

    def estimate(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """Refresh the lowest mode. surface(x) is one image shaped (1, 3N)."""

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """
        Estimate the mode, invert the force, and take one translation. A converged step certifies the saddle index; with escape_attempts set, a step that pushes off a saddle of index two or more reports status 0.
        """

    def set_position(self, x: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], gradient: object | None = None) -> None:
        """
        Move to a new point. gradient, when given, skips the next centre evaluation.
        """

    def position(self) -> NDArray[numpy.float64]:
        """Copy of the current position."""

    def mode(self) -> NDArray[numpy.float64]:
        """Copy of the current mode."""

    def saddle_index(self) -> SaddleIndex:
        """
        Certificate of the current position (ABI minor 40). On by default; a push or a move drops it.
        """

    def set_saddle_check(self, enabled: bool = True, escape_attempts: int = 0, escape_push: float = 0.1, lowest: int = 4, max_actions: int = 100, dr: float = 0.001, residual_tol: float = 0.01, negative_tol: float = 0.001) -> None:
        """
        Replace the saddle check. enabled=False turns it off. escape_attempts above 0 pushes a converged point of index two or more by escape_push, the largest per-atom displacement, doubled on each later attempt, along its extra negative modes and searches again. The block size stays 2, finite differences stay forward, and the seed stays at the deterministic C default.
        """

class Band:
    def __init__(self, positions: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], k: float = 5.0, climb: bool = True, ci_after: float = 0.5, ci_after_rel: float = 0.0, projection: str = 'neb', tangent: str = 'improved', method: str = 'fire', memory: int = 20, force_tol: float = 0.001, max_move: float = 0.2, time_step: float = 1.0, remove_translation: bool = True, min_mode: bool = False, string: bool = False, reparametrization: str = 'not-a-knot', cell: object | None = None, fixed: object | None = None, fire_variant: str = 'rgmin') -> None:
        """
        Stepping band session for NEB and the simplified string method (E, Ren and Vanden-Eijnden 2007). positions is (n_images >= 3, 3N). string=True evolves interior images under the full potential force and reparametrizes to equal arc length on 'not-a-knot' (or 'spline') or 'linear', anchoring an armed climbing image. fire_variant is rgmin (default) or guenole2020, and guenole2020 needs method='fire'.
        """

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """
        One band or simplified-string step. surface(x) receives (rows, 3N) and returns (energies, gradients).
        """

    def run(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], max_steps: int = 1000) -> SessionReport:
        """Loop step until convergence or max_steps."""

    def positions(self) -> NDArray[numpy.float64]:
        """Copy of the current band positions, shaped (n_images, 3N)."""

    def set_positions(self, positions: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)]) -> None:
        """Replace the band positions; unchanged rows keep cached evaluations."""

    def evaluation(self) -> tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]:
        """Cached (energies, gradients, projected) at the current band."""

    def set_string(self, enabled: bool = True, reparametrization: str = 'not-a-knot') -> None:
        """
        Enable or clear the simplified string method on the band (ABI minor 44).
        """

    def set_free_end(self, enabled: bool = True, side: str = 'last', target_energy: object | None = None, max_cuts: int = 2, cut_force: float = 0.0, energy_tol: float = 0.001, stability: int = 2, window_offset: int = 1, cubic: bool = True) -> None:
        """Enable or clear free-end adaptive NEB on the band (ABI minor 45)."""

    def set_refine(self, enabled: bool = True, threshold: float = 0.0, memory: int = 20) -> None:
        """
        Install or clear the per-step L-BFGS refine stepper (ABI minor 60). A threshold of 0 selects 0.5, in the host's force units.
        """

    def is_refining(self) -> bool:
        """True when the last first-order step used the refine stepper."""

    def target_energy_residual(self) -> float | None:
        """
        Signed target-energy residual E(x_end) - E_target from the last free-end step.
        """

    def free_end_cuts(self) -> int:
        """
        Number of adaptive cut-and-remesh refinements performed so far (ABI minor 45).
        """

    def set_fixed_atoms(self, fixed: Annotated[NDArray[numpy.uint8], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> None:
        """Replace the per-atom fixed mask (1 fixed, 0 free)."""

    def saddle_index(self) -> SaddleIndex:
        """
        Certificate of the climbing image at its current position (ABI minor 40).
        """

    def set_saddle_check(self, enabled: bool = True, escape_attempts: int = 0, escape_push: float = 0.1, lowest: int = 4, max_actions: int = 100, dr: float = 0.001, residual_tol: float = 0.01, negative_tol: float = 0.001) -> None:
        """Replace the climbing image's saddle check; enabled=False turns it off."""

    def reset(self) -> None:
        """Drop optimizer history, climbing state, and all cached surface values."""

    def restart(self) -> None:
        """
        Drop optimizer history and climbing state, keeping cached surface values.
        """

class GrowingString:
    def __init__(self, reactant: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], product: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], n_images: int = 11, frontier_tol: float = 0.2, min_steps_per_node: int = 1, max_steps_per_node: int = 0, join_tol: float | None = None, climb: bool = True, ci_after: float = 0.5, ci_after_rel: float = 0.0, method: str = 'fire', memory: int = 20, force_tol: float = 0.001, max_move: float = 0.2, remove_translation: bool = True, min_mode: bool = False, reparametrization: str = 'not-a-knot', cell: object | None = None, fixed: object | None = None) -> None:
        """
        Growing string session (Peters, Heyden, Bell and Chakraborty 2004, ABI minor 44).
        """

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """One growing-string or joined simplified-string step."""

    def run(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], max_steps: int = 1000) -> SessionReport:
        """Loop step until the fragments join and converge, or until max_steps."""

    def n_images(self) -> int:
        """
        Active image count (left_nodes + right_nodes while growing, n_images once joined).
        """

    def nodes_added(self) -> int:
        """
        Nodes the last step grew on the reactant and product fragments (0, 1, or 2).
        """

    def joined(self) -> bool:
        """
        True once the reactant and product fragments have joined into a StringSession.
        """

    def positions(self) -> NDArray[numpy.float64]:
        """Copy of the active positions, shaped (active_images, 3N)."""

    def ids(self) -> NDArray[numpy.uint64]:
        """Stable uint64 image IDs of the active rows."""

    def set_fixed_atoms(self, fixed: Annotated[NDArray[numpy.uint8], dict(shape=(None,), order='C', device='cpu', writable=False)]) -> None:
        """Replace the per-atom fixed mask (1 fixed, 0 free)."""

    def saddle_index(self) -> SaddleIndex:
        """
        Certificate of the climbing image once joined and converged (ABI minor 44).
        """

class SellaSaddle:
    def __init__(self, x: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], masses: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], order: int = 1, delta: float = 0.1, force_tol: float = 0.001) -> None:
        """
        Order-1 Sella saddle search. masses has one entry per atom, in the caller's mass unit. delta is the initial trust radius per free coordinate.
        """

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """
        One partitioned-RFO trust step. surface(x) is one image shaped (1, 3N). Once the force is gone the step looks for a negative curvature, and later steps neither move nor call surface.
        """

    def end(self) -> int:
        """
        What is known of the point where the search stands, as a rgsaddle.SearchEnd value.
        """

    def set_end_check(self, max_calls: int = 100, dr: float = 0.001) -> None:
        """
        Bound the surface calls of the check at the end, and set the displacement of its force differences. max_calls=0 turns the check off.
        """

    def position(self) -> NDArray[numpy.float64]:
        """Copy of the current Cartesian position."""

class IrcReport:
    @property
    def energy(self) -> float:
        """Energy of the accepted point."""

    @property
    def max_force(self) -> float:
        """Force norm of the session's force_gate there."""

    @property
    def arc(self) -> float:
        """Mass-weighted length of the branch from the saddle."""

    @property
    def inner_steps(self) -> int:
        """Inner trials of the step."""

    @property
    def at_minimum(self) -> bool:
        """True when the branch has reached its minimum."""

    @property
    def evaluations(self) -> int:
        """Surface evaluations of the step."""

class IrcPath:
    def __len__(self) -> int: ...

    @property
    def positions(self) -> NDArray[numpy.float64]:
        """
        Accepted points in path order, shape (points, 3N). The saddle is not one.
        """

    @property
    def energies(self) -> NDArray[numpy.float64]:
        """Energy of each point."""

    @property
    def max_forces(self) -> NDArray[numpy.float64]:
        """Force norm of each point."""

    @property
    def arcs(self) -> NDArray[numpy.float64]:
        """Mass-weighted length of the branch from the saddle to each point."""

    @property
    def at_minimum(self) -> bool:
        """
        True when the last point is the minimum, false when the steps ran out first.
        """

    @property
    def evaluations(self) -> int:
        """Surface evaluations of the accepted steps."""

class Irc:
    def __init__(self, saddle: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], masses: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], mode: Annotated[NDArray[numpy.float64], dict(shape=(None,), order='C', device='cpu', writable=False)], direction: str = 'forward', *, kind: int = 2, dx: float = 0.1, force_tol: float = 0.05, force_gate: int = 2, max_inner: int = 10, kick: float = 0.0, max_step: float = 0.0, min_step: float = 0.0, adaptive: bool = False) -> None:
        """
        Intrinsic reaction coordinate from a first-order saddle. saddle and mode have length 3N and masses has one entry per atom. mode is the Cartesian direction of negative curvature. Its sign is not used: forward is the direction whose first nonzero component is positive. kind is an IrcKind and force_gate a ForceGate. dx is the mass-weighted step. kick is the length of the first displacement, and max_step and min_step bound an adaptive Morokuma step; each is dx when it is not positive.
        """

    @staticmethod
    def from_surface(surface: Callable[[numpy.typing.NDArray[numpy.float64]], tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], saddle: numpy.typing.NDArray[numpy.float64], masses: numpy.typing.NDArray[numpy.float64], seed: numpy.typing.NDArray[numpy.float64], direction: str = 'forward', *, kind: int = 2, dx: float = 0.1, force_tol: float = 0.05, force_gate: int = 2, max_inner: int = 10, kick: float = 0.0, max_step: float = 0.0, min_step: float = 0.0, adaptive: bool = False, dr: float = 0.001, krylov_dim: int = 12) -> Irc:
        """
        Same session, launched along the lowest mode of the mass-weighted Hessian at saddle. Lanczos finds it from seed with surface calls dr apart, at most krylov_dim directions.
        """

    def step(self, surface: Callable[[numpy.typing.NDArray[numpy.float64]], tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> IrcReport:
        """
        Take one step. surface(x) gets one image shaped (1, 3N) and returns the energy, shape (1,), and the gradient, which is minus the force, shape (1, 3N).
        """

    def trace(self, surface: Callable[[numpy.typing.NDArray[numpy.float64]], tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], max_steps: int = 500) -> IrcPath:
        """
        Step until the branch reaches its minimum or max_steps are spent, and return the branch. A later step reuses the surface call of the one before it. When the surface fails, the exception names the step, path() has the points before it, and a second call goes on from the last of them.
        """

    def path(self) -> IrcPath:
        """Accepted points of the branch since the saddle."""

    def position(self) -> NDArray[numpy.float64]:
        """
        Copy of the last accepted point, or of the saddle before the first step.
        """

    def set_direction(self, direction: str) -> None:
        """
        Go back to the saddle, forget the branch, and leave it forward or reverse.
        """

    def set_lengths(self, *, kick: float = 0.0, max_step: float = 0.0, min_step: float = 0.0, adaptive: bool = False) -> None:
        """
        Replace the kick and the Morokuma bounds of the constructor. The geometry stays.
        """

    def reset(self) -> None:
        """
        Forget the curvature model, as after a change of the surface. The point and the branch stay.
        """

class CriticalPoint:
    @property
    def position(self) -> NDArray[numpy.float64]:
        """Coordinates of the certified point."""

    @property
    def energy(self) -> float:
        """Energy at that point."""

    @property
    def index(self) -> int:
        """Saddle index: curvatures under the certificate threshold."""

    @property
    def curvatures(self) -> NDArray[numpy.float64]:
        """Lowest certified curvatures, ascending."""

    @property
    def evaluations(self) -> int:
        """Force evaluations spent accepting this node."""

class LandscapeEdge:
    @property
    def parent(self) -> int:
        """Index of the parent node."""

    @property
    def child(self) -> int:
        """Index of the child node."""

    @property
    def direction(self) -> int:
        """Column of the parent's unstable block."""

    @property
    def sign(self) -> int:
        """+1 or -1, the sense of the push."""

    @property
    def evaluations(self) -> int:
        """Force evaluations of this leg."""

class PathwayMap:
    @property
    def nodes(self) -> list[CriticalPoint]:
        """Certified critical points, parent first."""

    @property
    def edges(self) -> list[LandscapeEdge]:
        """Downward connections."""

    @property
    def evaluations(self) -> int:
        """Every force evaluation of the search."""

class Landscape:
    def __init__(self, position: numpy.typing.NDArray[numpy.float64], modes: numpy.typing.NDArray[numpy.float64] | None = None, duplicate_distance: float = 0.001, push: float = 0.1, max_nodes: int = 64, max_evaluations: int = 100000, max_steps: int = 2000, force_tol: float = 0.001, relax_force_tol: float = 0.001, max_move: float = 0.2, max_atom_move: float = 0.1, initial_step: float = 0.1, dr: float = 0.001, rotation_tol: float = 0.0001, residual_tol: float = 0.0001, max_rotations: int = 20, max_block_iterations: int = 30, method: str = 'dimer') -> None:
        """
        Downward pathway search from a critical point. position is 3N. modes is (3N, k) or None. method is dimer, lanczos, or lobpcg.
        """

    def run(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], hessian: Callable[..., numpy.typing.NDArray[numpy.float64]] | None = None) -> PathwayMap:
        """
        Follow every unstable direction down to minima. surface(x) is one image shaped (1, 3N). hessian(x, v) returns the Hessian action at geometry x, or is omitted. A node or evaluation limit raises ValueError and returns no pathway.
        """

class DescriptorBand:
    def __init__(self, positions: Annotated[NDArray[numpy.float64], dict(shape=(None, None), order='C', device='cpu', writable=False)], descriptor: str = 'soap', cutoff: float = 5.0, max_radial: int = 4, max_angular: int = 3, gaussian_width: float = 0.35, morse_alpha: float = 1.5, damping: float = 0.001, spring_k: float = 5.0, k_min: float = 1.0, k_max: float = 10.0, climb: bool = True, ci_trigger_force: float = 1.0, trust_radius: float = 0.25, max_move: float = 0.08, force_tol: float = 0.001, step_size: float = 0.03, manifold_tangent_projection: bool = True, energy_weighted_springs: bool = True, remove_translation: bool = True, lbfgs_history: int = 10, scale_normalized_damping: bool = True, mean_aggregation: bool = False, atomic_numbers: object | None = None, cell: object | None = None, fixed: object | None = None) -> None:
        """
        Riemannian descriptor-space NEB session (SOAP, ACE, MorsePair, or InvDist) powered by rgdesc-core and rgsafemath-core.
        """

    def step(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]]) -> SessionReport:
        """One Riemannian descriptor-space NEB step."""

    def run(self, surface: Callable[..., tuple[numpy.typing.NDArray[numpy.float64], numpy.typing.NDArray[numpy.float64]]], max_steps: int = 500) -> SessionReport:
        """Loop step until convergence or max_steps."""

    def positions(self) -> NDArray[numpy.float64]:
        """Copy of the current band positions, shaped (n_images, 3N)."""

    def energies(self) -> NDArray[numpy.float64]:
        """Copy of the most recent band energies, shaped (n_images,)."""

def raise_status(code: int) -> bool:
    """
    Map an rgsaddle_status_t value. The message is the stored text, or the status name when that text is empty. The stored text is cleared. True on OK. False is not used: convergence is not a status code.
    """
