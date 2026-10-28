import os
from timeit import default_timer as timer

from mpi4py.MPI import COMM_WORLD

import ngsolve as ngs
from ngsolve import (Mesh, CoefficientFunction, LinearForm, BilinearForm,
                     dx, ds, Integrate, H1, FESpace, grad, 
                     CompressCompound, GridFunction, BND, FacetFESpace,
                     specialcf, TaskManager, ngsglobals, BaseMatrix, Projector, BaseVector, BitArray, Norm, TimeFunction, Preconditioner, sqrt, InnerProduct, grad, Norm, dx, BND, TaskManager)
from netgen.geom2d import SplineGeometry
import netgen.meshing as ngm
from netgen.meshing import meshsize
from ngsolve import VTKOutput
from ngsolve import Preconditioner
from ngsolve.solvers import GMRes
from ngsolve.krylovspace import GMResSolver, QMRSolver, MinResSolver, RichardsonSolver
from typing import Optional, Callable, Union
from netgen.libngpy._meshing import _PushStatus, _GetStatus, _SetThreadPercentage
from math import log
import csv

import threading, time
try:
    import psutil
except ImportError:
    psutil = None

def _get_rss_mb():
    if psutil is None:
        return None
    return psutil.Process().memory_info().rss / (1024**2)

class PeakRSS:
    """Context manager that samples RSS while active to estimate peak MB."""
    def __init__(self, interval=0.05):
        self.interval = interval
        self._stop = threading.Event()
        self.peak_mb = None
        self.start_mb = None
        self.end_mb = None
        self._thr = None

    def _run(self):
        while not self._stop.is_set():
            mb = _get_rss_mb()
            if mb is not None:
                if self.peak_mb is None or mb > self.peak_mb:
                    self.peak_mb = mb
            time.sleep(self.interval)

    def __enter__(self):
        self.start_mb = _get_rss_mb()
        self.peak_mb = self.start_mb
        if psutil is not None:
            self._thr = threading.Thread(target=self._run, daemon=True)
            self._thr.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self._stop.set()
        if self._thr is not None:
            self._thr.join()
        self.end_mb = _get_rss_mb()


if os.name == "nt":
    _clear_line_command = ""
else:
    _clear_line_command = "\33[2K"

linear_solver_param_doc = """
mat : BaseMatrix
  The left hand side of the equation to solve.

pre : Preconditioner, BaseMatrix = None
  If provided, the preconditioner for the system.

freedofs : BitArray = None
  If no preconditioner is provided, the BitArray of the FESpace freedofs must be given.

tol : double = 1e-12
  Relative tolerance for the residuum reduction.

maxiter : int = 100
  Maximum number of iterations, if reached solver will emit a warning.

callback : Callable[[int, float], None] = None
  Callback function that is called with iteration number and residual in each iteration step.

callback_sol : Callable[[BaseVector], None] = None
  Callback function that is called with solution x_k in each iteration step.

printrates : bool = False
  Print iterations to stdout. One can give a string to be passed as an `end`
  argument to the print function, for example:
  >>> printrates="\r"
  will call
  >>> print("iteration = 1, residual = 1e-3", end="\r")
  if "\r" is passed, a final output will also be printed.
"""

class LinearSolver(BaseMatrix):
    """Base class for linear solvers.
""" + linear_solver_param_doc
    name = "LinearSolver"
    def __init__(self, mat : BaseMatrix,
                 pre : Optional[Preconditioner] = None,
                 freedofs : Optional[BitArray] = None,
                 tol : float = None,
                 maxiter : int = 100,
                 atol : float = None,
                 callback : Optional[Callable[[int, float], None]] = None,
                 callback_sol : Optional[Callable[[BaseVector], None]] = None,
                 printrates : bool = False):
        super().__init__()
        if atol is None and tol is None:
            tol = 1e-12
        self.mat = mat
        self.pre = pre 
        self.tol = tol
        self.atol = atol
        self.maxiter = maxiter
        self.callback = callback
        self.callback_sol = callback_sol
        self.printrates = printrates
        self.residuals = []
        self.iterations = 0
        self.freedofs = freedofs

    @TimeFunction
    def Solve(self, rhs : BaseVector, sol : Optional[BaseVector] = None,
              initialize : bool = True) -> BaseVector:
        self.iterations = 0
        self.residuals = []
        old_status = _GetStatus()
        _PushStatus(self.name + " Solve")
        _SetThreadPercentage(0)
        if sol is None:
            sol = rhs.CreateVector()
            initialize = True
        if initialize:
            sol[:] = 0
        self.sol = sol
        self._SolveImpl(rhs=rhs, sol=sol)
        if old_status[0] != "idle":
            _PushStatus(old_status[0])
            _SetThreadPercentage(old_status[1])
        return sol

    def Height(self) -> int:
        return self.mat.width

    def Width(self) -> int:
        return self.mat.height

    def CreateVector(self,col):
        return self.mat.CreateVector(not col)
    
    def IsComplex(self) -> bool:
        return self.mat.IsComplex()

    def Mult(self, x : BaseVector, y : BaseVector) -> None:
        self.Solve(rhs=x, sol=y, initialize=True)

    def Update(self):
        if hasattr(self.pre, "Update"):
            self.pre.Update()

    def CheckResidual(self, residual):
        self.iterations += 1
        self.residuals.append(residual)
        if len(self.residuals) == 1:
            if self.tol is None:
                self._final_residual = self.atol
            else:
                self._final_residual = residual * self.tol
                if self.atol is not None:
                    self._final_residual = max(self._final_residual, self.atol)
        else:
            if self.callback is not None:
                self.callback(self.iterations, residual)
            if self.callback_sol is not None:
                self.callback_sol(self.sol)
        if self.residuals[0] != 0:
            logerrstop = log(self._final_residual)
            logerrfirst = log(self.residuals[0])
            if residual == 0:
                _SetThreadPercentage(100)
            else:
                _SetThreadPercentage(100.*max(self.iterations/self.maxiter,
                                              (log(residual)-logerrfirst)/(logerrstop - logerrfirst)))
        if self.printrates:
            print("{}{} iteration {}, residual = {}     ".format(_clear_line_command, self.name, self.iterations, residual), end="\n" if isinstance(self.printrates, bool) else self.printrates)
            if self.iterations == self.maxiter and residual > self._final_residual:
                print("{}WARNING: {} did not converge to TOL".format(_clear_line_command, self.name))
        is_converged = self.iterations >= self.maxiter or residual <= self._final_residual
        if is_converged and self.printrates == "\r":
            print("{}{} {}converged in {} iterations to residual {}".format(_clear_line_command, self.name, "NOT " if residual >= self._final_residual else "", self.iterations, residual))
        return is_converged
    
class BiCGStabSolver(LinearSolver):
    """Preconditioned conjugate gradient method

    Parameters
    ----------

""" + linear_solver_param_doc + """

conjugate : bool = False
  If set to True, then the complex inner product is used, else a pseudo inner product that makes CG work with complex symmetric matrices.
"""
    name = "BiCGStab"

    def __init__(self, *args,
                 conjugate : bool = False,
                 abstol : float = None,
                 maxsteps : int = None,
                 printing : bool = False,
                 **kwargs):
        if printing:
            print("WARNING: printing is deprecated, use printrates instead!")
            kwargs["printrates"] = printing
        if abstol is not None:
            print("WARNING: abstol is deprecated, use atol instead!")
            kwargs["abstol"] = abstol
        if maxsteps is not None:
            print("WARNING: maxsteps is deprecated, use maxiter instead!")
            kwargs["maxiter"] = maxsteps
        super().__init__(*args, **kwargs)
        self.conjugate = conjugate

    # for backward compatibility
    @property
    def errors(self):
        return self.residuals

    def _SolveImpl(self, rhs: BaseVector, sol: BaseVector):
        # Allocate work vectors
        r, r_tilde, p, p_tilde, s, s_tilde, t, v = [sol.CreateVector() for _ in range(8)]
        conj = self.conjugate

        # Freedofs projector (respect Dirichlet/static condensation)
        preI = Projector(self.freedofs, True) if self.freedofs is not None else None

        # Initial residual r = P (b - A x)
        r.data = rhs - self.mat * sol
        if preI is not None:
            r.data = preI * r

        r_tilde.data = r   # fixed "shadow" residual
        rho_new = r_tilde.InnerProduct(r, conjugate=conj)
        p.data = r

        # First residual sets the target inside CheckResidual
        if self.CheckResidual(Norm(r)):
            return

        for _ in range(1, self.maxiter+1):
            # Apply preconditioner to search direction
            p_tilde.data = self.pre * p if self.pre is not None else p

            # v = P (A p_tilde)
            v.data = self.mat * p_tilde
            if preI is not None:
                v.data = preI * v

            denom_v = r_tilde.InnerProduct(v, conjugate=conj)
            if abs(denom_v) < 1e-30:
                # breakdown; give up cleanly
                return
            alpha = rho_new / denom_v

            # s = P (r - alpha v)
            s.data = r
            s.data -= alpha * v
            if preI is not None:
                s.data = preI * s

            # If s already tiny, accept the alpha step and exit
            if self.CheckResidual(Norm(s)):
                sol.data += alpha * p_tilde
                return

            # s_tilde = pre * s ; t = P (A s_tilde)
            s_tilde.data = self.pre * s if self.pre is not None else s
            t.data = self.mat * s_tilde
            if preI is not None:
                t.data = preI * t

            tt = t.InnerProduct(t, conjugate=conj)
            if abs(tt) < 1e-30:
                return
            omega = t.InnerProduct(s, conjugate=conj) / tt

            # x_{k+1} = x_k + alpha p_tilde + omega s_tilde
            sol.data += alpha * p_tilde + omega * s_tilde

            # r_{k+1} = P (s - omega t)
            r.data = s
            r.data -= omega * t
            if preI is not None:
                r.data = preI * r

            # Check true projected residual
            if self.CheckResidual(Norm(r)):
                return

            # Update BiCGStab recurrences
            rho_old = rho_new
            rho_new = r_tilde.InnerProduct(r, conjugate=conj)
            if abs(omega) < 1e-30 or abs(rho_old) < 1e-30:
                return
            beta = (rho_new / rho_old) * (alpha / omega)
            p.data = r
            p.data += beta * (p - omega * v)

    #"""
def BiCGStab(mat, rhs, freedofs=None, pre=None, sol=None, tol=1e-12, maxsteps = 100, printrates = True, initialize = True, conjugate=False, callback=None, **kwargs):
    """preconditioned biconjugate gradient stabalized method
    """
    solver = BiCGStabSolver(mat=mat, freedofs=freedofs , pre=pre, conjugate=conjugate, tol=tol, maxiter=maxsteps,
                      callback=callback, printrates=printrates, **kwargs)
    solver.Solve(rhs=rhs, sol=sol, initialize=initialize)
    return solver.sol


# -------------------- constants --------------------
D_an = 1.0e-7     # m^2/s
D_ca = 1.0e-7
z_an = -1.0
z_ca =  1.0
z_fc = -1.0
Farad = 9.6487e4  # C/mol
eps0  = 8.854e-12 # As/Vm
epsR  = 100.0
Temp  = 293.0
R     = 8.3143

Poten   = 50.0e-3
psi_in  = -22.6322e-3
psi_out = 0.0
an_in, an_out = 0.4142, 1.0
ca_in, ca_out = 2.4142, 1.0

# -------------------- mesh --------------------

geo = SplineGeometry()
#outer square 15mm x 15mm with named boundaries
geo.AddRectangle((0,0), (15e-3, 15e-3), bcs=["b","r","t","l"], leftdomain=1, rightdomain=0)
#inner circle (material "inner")
geo.AddCircle((7.5e-3, 7.5e-3), 2.5e-3, bc="circle", leftdomain=2, rightdomain=1, maxh=0.01e-3)
#geo.AddCircle((7.5e-3, 7.5e-3), 2.5e-3, bc="circle", leftdomain=2, rightdomain=1, maxh=0.1e-3)
geo.SetMaterial(1, "outer")
geo.SetMaterial(2, "inner")
#ngmesh = geo.GenerateMesh(meshsize.moderate)
with TaskManager():
    ngmesh = geo.GenerateMesh(maxh=0.05e-3, grading=0.2)
    #ngmesh = geo.GenerateMesh(meshsize.fine)
    mesh = Mesh(ngmesh)


print(mesh.GetBoundaries())

# fixed charge density indicator (inner=2, outer=0) used in RHS
domain_FCD = {"inner": 2, "outer": 0}
cf_FCD = mesh.MaterialCF(domain_FCD)

# -------------------- spaces & unknowns --------------------
fes_1 = H1(mesh, order=2, dirichlet="l|r")
fes   = FESpace([fes_1, fes_1, fes_1])
fes   = ngs.CompressCompound(fes)

#print(f"{fes.ndof} DOFs on rank {COMM_WORLD.rank}.")
print("Global DOFs: ", fes.ndof)

gfu      = GridFunction(fes)
gfu_an, gfu_ca, gfu_psi = gfu.components

# -------------------- consistent initial guess --------------------
# psi: Dirichlet on boundaries, interior piecewise constant
gfu_psi.Set(mesh.BoundaryCF({"l": -Poten, "r": Poten}, default=0), BND)
gfu_psi_int = GridFunction(fes_1)
gfu_psi_int.Interpolate(CoefficientFunction([psi_in if m=="inner" else psi_out for m in mesh.GetMaterials()]))

free_dofs = fes_1.FreeDofs()
for dof in range(fes_1.ndof):
    if free_dofs[dof]:
        gfu_psi.vec.data[dof] = gfu_psi_int.vec[dof]

# an: boundary 1.0 on l|r, interior piecewise constant
gfu_an.Set(mesh.BoundaryCF({"l": 1.0, "r": 1.0}, default=0), definedon=mesh.Boundaries("l|r"))
gfu_an_int = GridFunction(fes_1)
gfu_an_int.Interpolate(CoefficientFunction([an_in if m=="inner" else an_out for m in mesh.GetMaterials()]))
for dof in range(fes_1.ndof):
    if free_dofs[dof]:
        gfu_an.vec.data[dof] = gfu_an_int.vec[dof]

# ca: boundary 1.0 on l|r, interior piecewise constant
gfu_ca.Set(mesh.BoundaryCF({"l": 1.0, "r": 1.0}, default=0), definedon=mesh.Boundaries("l|r"))
gfu_ca_int = GridFunction(fes_1)
gfu_ca_int.Interpolate(CoefficientFunction([ca_in if m=="inner" else ca_out for m in mesh.GetMaterials()]))
for dof in range(fes_1.ndof):
    if free_dofs[dof]:
        gfu_ca.vec.data[dof] = gfu_ca_int.vec[dof]

# keep a clean copy of the initial guess for all runs
gfu_init = GridFunction(fes); gfu_init.vec.data = gfu.vec

# -------------------- weak form --------------------
u_an, u_ca, u_psi = fes.TrialFunction()
v_an, v_ca, v_psi = fes.TestFunction()

a = BilinearForm(fes)
a += D_an*(-InnerProduct(grad(u_an),grad(v_an))*dx - (Farad/(R*Temp))*z_an*u_an*InnerProduct(grad(u_psi),grad(v_an))*dx)
a += D_ca*(-InnerProduct(grad(u_ca),grad(v_ca))*dx - (Farad/(R*Temp))*z_ca*u_ca*InnerProduct(grad(u_psi),grad(v_ca))*dx)
a += InnerProduct(grad(u_psi),grad(v_psi))*dx - (Farad/(eps0*epsR))*(z_an*u_an + z_ca*u_ca + z_fc*cf_FCD)*v_psi*dx

prebuilt_pcs = {}
# create BDDC before assembling the matrix (BDDC requirement)
try:
    prebuilt_pcs["bddc"] = Preconditioner(a, "bddc")
except Exception as ex:
    print(f"Warning: could not pre-create BDDC: {ex}")


a.Assemble()

# -------------------- solve with NGSolve.Newton for different inverses --------
from ngsolve.solvers import Newton
from ngsolve.nonlinearsolvers import NewtonSolver

def solve_with_inverse(gfu_template: GridFunction, inverse_name: str):
    """Run Newton with a given inverse; return (ok, time, solution, error_msg, meta)."""
    gfu_loc = GridFunction(gfu_template.space)
    gfu_loc.vec.data = gfu_template.vec
    t0 = timer()
    meta = {"newton_iters": None}
    ok, err = True, None  # <- set defaults so they exist on success
    rss_start = rss_peak = rss_end = None  # <- in case psutil isn't available or we error early

    try:
        with PeakRSS() as mem:
            with TaskManager():
                retcode, nit = Newton(a, gfu_loc,
                                      freedofs=gfu_loc.space.FreeDofs(),
                                      maxit=20, maxerr=1e-6,
                                      inverse=inverse_name,
                                      dampfactor=1.0,
                                      printing=True)
        meta["newton_iters"] = nit
        rss_start, rss_peak, rss_end = mem.start_mb, mem.peak_mb, mem.end_mb
    except Exception as ex:
        ok, err = False, str(ex)

    meta["rss_start_mb"] = rss_start
    meta["rss_peak_mb"]  = rss_peak
    meta["rss_end_mb"]   = rss_end

    t1 = timer()
    return ok, (t1 - t0), gfu_loc, err, meta



def solve_with_krylov(gfu_template, pretype, lin_solver_cls,
                      tol=1e-8, maxsteps=2000, printrates=True):
    """
    Run Newton using <lin_solver_cls> + Preconditioner(pretype).
    lin_solver_cls can be GMResSolver, QMRSolver, MinResSolver, RichardsonSolver, BiCGStabSolver.
    """
    gfu_loc = GridFunction(gfu_template.space)
    gfu_loc.vec.data = gfu_template.vec

    t0 = timer()
    meta = {"newton_iters": None, "rss_start_mb": None, "rss_peak_mb": None, "rss_end_mb": None}
    ok, err_msg = True, None

    try:
        with PeakRSS() as mem:
            with TaskManager():
                # Assemble J(u) once so 'pc.Update()' matches the current matrix on the first Newton step
                a.AssembleLinearization(gfu_loc.vec)

                pc = prebuilt_pcs["bddc"] if (pretype == "bddc" and "bddc" in prebuilt_pcs) else Preconditioner(a, pretype)
                pc.Update()

                # Common args for Krylov LinearSolver classes
                ls_args = dict(pre=pc, tol=tol, maxiter=maxsteps, printrates=printrates)
                # BiCGStabSolver needs a freedofs Projector:
                if lin_solver_cls is BiCGStabSolver:
                    ls_args["freedofs"] = gfu_loc.space.FreeDofs(a.condense)

                solver = NewtonSolver(
                    a=a, u=gfu_loc,
                    lin_solver_cls=lin_solver_cls,
                    lin_solver_args=ls_args
                )
                retcode, nit = solver.Solve(maxit=200, maxerr=1e-6, dampfactor=1.0, printing=True)

        meta["newton_iters"] = nit
        meta["rss_start_mb"] = mem.start_mb
        meta["rss_peak_mb"]  = mem.peak_mb
        meta["rss_end_mb"]   = mem.end_mb

    except Exception as ex:
        ok, err_msg = False, f"[{lin_solver_cls.__name__}/{pretype}] {type(ex).__name__}: {ex}"

    t1 = timer()
    return ok, (t1 - t0), gfu_loc, err_msg, meta


# ---------- lists to try ----------
inverse_names   = ["mumps", "pardiso"]   # (UMFPACK handled separately as baseline)
#inverse_names = []
#gmres_precs     = ["local", "multigrid", "bddc"]
# "h1amg" segfault
results = []
ref_solution = None
ref_name = None

# --- Baseline: UMFPACK first ---
BASELINE = "umfpack"
#BASELINE = "pardiso"
print(f"\n=== Baseline run with inverse: {BASELINE} ===")
ok, elapsed, sol, err, meta = solve_with_inverse(gfu_init, BASELINE)
if ok:
    ref_solution = GridFunction(fes); ref_solution.vec.data = sol.vec
    ref_name = BASELINE

    # VTK for baseline
    an_sol, ca_sol, psi_sol = sol.components
    vtk_filename = f"vtk_{BASELINE}"
    vtk = VTKOutput(mesh,
                    coefs=[an_sol, ca_sol, psi_sol],
                    names=["anion", "cation", "potential"],
                    filename=vtk_filename,
                    subdivision=2)
    vtk.Do()
    print(f"VTK file written: {vtk_filename}.vtu")

    results.append({"name": BASELINE, "ok": True, "time": elapsed,
                    "abs": (0.0, 0.0, 0.0), "rel": (0.0, 0.0, 0.0),
                    "newton_iters": meta.get("newton_iters"),
                     "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
    
    print(f"{BASELINE}: SUCCESS in {elapsed:.2f}s (baseline)")
else:
    print(f"{BASELINE}: SKIPPED (not available or failed): {err}")
    results.append({"name": BASELINE, "ok": False, "time": None,
                    "abs": (None, None, None), "rel": (None, None, None),
                    "newton_iters": None,                         
                    "rss_start_mb": meta.get("rss_start_mb"),
                    "rss_peak_mb":  meta.get("rss_peak_mb"),
                    "rss_end_mb":   meta.get("rss_end_mb")})

# --- (optional) other direct inverses, compared to UMFPACK baseline if it succeeded ---
print("\n=== Running NGSolve.Newton with other direct inverses ===")
for inv in inverse_names:
    print(f"\n--- Inverse: {inv} ---")
    ok, elapsed, sol, err, meta = solve_with_inverse(gfu_init, inv)
    if not ok:
        print(f"{inv}: SKIPPED (not available or failed): {err}")
        results.append({"name": inv, "ok": False, "time": None,
                        "abs": (None, None, None), "rel": (None, None, None),
                        "newton_iters": None,                         
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        continue

    # VTK
    an_sol, ca_sol, psi_sol = sol.components
    vtk_filename = f"vtk_{inv}"
    vtk = VTKOutput(mesh,
                    coefs=[an_sol, ca_sol, psi_sol],
                    names=["anion", "cation", "potential"],
                    filename=vtk_filename,
                    subdivision=2)
    vtk.Do()
    print(f"VTK file written: {vtk_filename}.vtu")

    if ref_solution is None:
        # If UMFPACK failed, make first success the reference
        ref_solution = GridFunction(fes); ref_solution.vec.data = sol.vec
        ref_name = inv
        results.append({"name": inv, "ok": True, "time": elapsed,
                        "abs": (0.0, 0.0, 0.0), "rel": (0.0, 0.0, 0.0),
                        "newton_iters": meta.get("newton_iters"), 
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        print(f"{inv}: SUCCESS in {elapsed:.2f}s (reference)")
    else:
        an_ref,  ca_ref,  psi_ref  = ref_solution.components
        def vec_abs_rel(u_ref_vec, u_vec):
            diff = u_ref_vec - u_vec
            abs_err = Norm(diff)
            refn = Norm(u_ref_vec)
            rel_err = abs_err / (refn if refn > 1e-14 else 1e-14)
            return abs_err, rel_err

        e_an_abs,  e_an_rel  = vec_abs_rel(an_ref.vec,  an_sol.vec)
        e_ca_abs,  e_ca_rel  = vec_abs_rel(ca_ref.vec,  ca_sol.vec)
        e_psi_abs, e_psi_rel = vec_abs_rel(psi_ref.vec, psi_sol.vec)

        results.append({"name": inv, "ok": True, "time": elapsed,
                        "abs": (e_an_abs, e_ca_abs, e_psi_abs),
                        "rel": (e_an_rel,  e_ca_rel,  e_psi_rel),
                        "newton_iters": meta.get("newton_iters"),
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        print(f"{inv}: SUCCESS in {elapsed:.2f}s")
        print(f"   vs {ref_name} -> "
              f"an abs/rel = {e_an_abs:.3e}/{e_an_rel:.3e}, "
              f"ca abs/rel = {e_ca_abs:.3e}/{e_ca_rel:.3e}, "
              f"psi abs/rel = {e_psi_abs:.3e}/{e_psi_rel:.3e}")


print("\n=== Running Newton with GMRES + preconditioners (iterative) ===")
krylov_tests = [
    #("gmres_local",       GMResSolver,       "local"),
    #("qmr_local",         QMRSolver,         "local"),
    #("richardson_local",  RichardsonSolver,  "local"), #does not work
    ("gmres_multigrid",      GMResSolver,       "multigrid"),
    #("qmr_multigrid",        QMRSolver,         "multigrid"), #does not work
    ("richardson_multigrid",  RichardsonSolver,  "multigrid"),
    ("BiCGStab_multigrid",  BiCGStabSolver,  "multigrid")
]

print("\n=== Newton with Krylov solvers (iterative) ===")
for name, cls, pre in krylov_tests:
    print(f"\n--- {name} ---")
    ok, elapsed, sol, err, meta = solve_with_krylov(gfu_init, pretype=pre, lin_solver_cls=cls)
    if not ok:
        print(f"{name}: SKIPPED (failed): {err}")
        results.append({"name": name, "ok": False, "time": None,
                        "abs": (None, None, None), "rel": (None, None, None),
                        "newton_iters": None,                         
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        continue

    # VTK
    an_sol, ca_sol, psi_sol = sol.components
    vtk_filename = f"vtk_{name}"   # <-- name, not tag
    vtk = VTKOutput(mesh,
                    coefs=[an_sol, ca_sol, psi_sol],
                    names=["anion", "cation", "potential"],
                    filename=vtk_filename,
                    subdivision=2)
    vtk.Do()
    print(f"VTK file written: {vtk_filename}.vtu")

    if ref_solution is None:
        ref_solution = GridFunction(fes); ref_solution.vec.data = sol.vec
        ref_name = name                  # <-- name, not tag
        results.append({"name": name, "ok": True, "time": elapsed,
                        "abs": (0.0, 0.0, 0.0), "rel": (0.0, 0.0, 0.0),
                        "newton_iters": meta.get("newton_iters"),                        
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        print(f"{name}: SUCCESS in {elapsed:.2f}s (reference)")
    else:
        an_ref, ca_ref, psi_ref = ref_solution.components
        def vec_abs_rel(u_ref_vec, u_vec):
            diff = u_ref_vec - u_vec
            abs_err = Norm(diff)
            refn = Norm(u_ref_vec)
            rel_err = abs_err / (refn if refn > 1e-14 else 1e-14)
            return abs_err, rel_err

        e_an_abs,  e_an_rel  = vec_abs_rel(an_ref.vec,  an_sol.vec)
        e_ca_abs,  e_ca_rel  = vec_abs_rel(ca_ref.vec,  ca_sol.vec)
        e_psi_abs, e_psi_rel = vec_abs_rel(psi_ref.vec, psi_sol.vec)

        results.append({"name": name, "ok": True, "time": elapsed,
                        "abs": (e_an_abs, e_ca_abs, e_psi_abs),
                        "rel": (e_an_rel,  e_ca_rel,  e_psi_rel),
                        "newton_iters": meta.get("newton_iters"),
                        "rss_start_mb": meta.get("rss_start_mb"),
                        "rss_peak_mb":  meta.get("rss_peak_mb"),
                        "rss_end_mb":   meta.get("rss_end_mb")})
        print(f"{name}: SUCCESS in {elapsed:.2f}s")
        print(f"   vs {ref_name} -> "
              f"an abs/rel = {e_an_abs:.3e}/{e_an_rel:.3e}, "
              f"ca abs/rel = {e_ca_abs:.3e}/{e_ca_rel:.3e}, "
              f"psi abs/rel = {e_psi_abs:.3e}/{e_psi_rel:.3e}")


print("\n=== Summary (direct inverses + GMRES) ===")
for r in results:
    if not r["ok"]:
        print(f"{r['name']:<14} : not available / failed")
        continue
    eabs = r["abs"]; erel = r["rel"]
    print(f"{r['name']:<14} : time = {r['time']:.2f}s, "
        f"abs(an,ca,psi)=({(eabs[0] or 0):.2e},{(eabs[1] or 0):.2e},{(eabs[2] or 0):.2e}), "
        f"rel(an,ca,psi)=({(erel[0] or 0):.2e},{(erel[1] or 0):.2e},{(erel[2] or 0):.2e}), "
        f"Newton iters = {r.get('newton_iters')}, "
        f"RSS start/peak/end MB = {r.get('rss_start_mb')}/{r.get('rss_peak_mb')}/{r.get('rss_end_mb')}")



csv_path = "summary_solvers.csv"
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([
        "name", "ok", "time_sec", "newton_iters",
        "abs_an", "abs_ca", "abs_psi",
        "rel_an", "rel_ca", "rel_psi",
        "rss_start_mb", "rss_peak_mb", "rss_end_mb"
    ])

    for r in results:
        ok = r["ok"]
        eabs = r["abs"]; erel = r["rel"]
        w.writerow([
            r["name"],
            int(ok),
            (f"{r['time']:.6f}" if ok and r["time"] is not None else ""),
            (r.get("newton_iters") if ok else ""),
            (f"{(eabs[0] or 0):.6e}" if ok else ""),
            (f"{(eabs[1] or 0):.6e}" if ok else ""),
            (f"{(eabs[2] or 0):.6e}" if ok else ""),
            (f"{(erel[0] or 0):.6e}" if ok else ""),
            (f"{(erel[1] or 0):.6e}" if ok else ""),
            (f"{(erel[2] or 0):.6e}" if ok else ""),
            (f"{r.get('rss_start_mb'):.2f}" if r.get('rss_start_mb') is not None else ""),
            (f"{r.get('rss_peak_mb'):.2f}"  if r.get('rss_peak_mb')  is not None else ""),
            (f"{r.get('rss_end_mb'):.2f}"   if r.get('rss_end_mb')   is not None else ""),
        ])

print(f"\nCSV summary written to: {csv_path}")
