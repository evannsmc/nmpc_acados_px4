"""
Quadrotor NMPC with Error-Based Cost using Euler Angles
========================================================

This MPC uses error-based cost formulation where:
- Stage cost output: [p_err, v_err, euler_err, u_err] = 13D
- Terminal cost output: [p_err, v_err, euler_err] = 9D
- References are passed as stage-wise parameters
- yref is ZERO because cost expression outputs errors

Key improvement: Wrapped yaw error using atan2(sin, cos) for proper angle wrapping.
"""

from acados_template import AcadosOcp, AcadosOcpSolver, AcadosModel
import numpy as np
from nmpc_acados_px4_utils.controller.nmpc.acados_model import QuadrotorEulerModel
import glob
import os
from scipy.linalg import block_diag


class QuadrotorEulerErrMPC:
    def __init__(self, generate_c_code: bool, quadrotor: QuadrotorEulerModel, horizon: float, num_steps: int,
                 variant: str = ''):
        self.model = AcadosModel()
        self.quad = quadrotor
        self.model_name = 'holybro_euler_err'
        self.horizon = horizon
        self.num_steps = num_steps

        self.hover_ctrl = np.array([self.quad.m * self.quad.g, 0., 0., 0.])

        self.ocp_solver = None
        self.generate_c_code = generate_c_code

        # === Put all generated artifacts under <this package>/acados_generated_files ===
        pkg_dir = os.path.dirname(os.path.abspath(__file__))
        parts = pkg_dir.split(os.sep)
        parts = ["src" if part in ("build", "install") else part for part in parts]
        pkg_dir = os.sep.join(parts)
        gen_root = os.path.join(pkg_dir, "acados_generated_files")
        os.makedirs(gen_root, exist_ok=True)

        # C code export dir and JSON path
        self.code_export_directory = os.path.join(gen_root, f"{self.model_name}_mpc_c_generated_code{variant}")
        self.json_path = os.path.join(self.code_export_directory, f"{self.model_name}_mpc_acados_ocp.json")

        # The ctypes interface releases Python's global lock while acados solves, so other
        # threads keep running (publishing, odometry). The Cython one does not.
        self.ocp_solver = self.create_solver(generate=self.generate_c_code)

    def build_ocp(self) -> AcadosOcp:
        """The MPC with error-based NONLINEAR_LS cost."""
        # Get dynamics and cost expressions from model
        f_expl, f_impl, x, xdot, u, full_ref, cost_y_expr, cost_y_expr_e = self.quad.dynamics()

        model = self.model
        model.f_expl_expr = f_expl
        model.f_impl_expr = f_impl
        model.x = x
        model.xdot = xdot
        model.u = u
        model.p = full_ref  # Stage-wise reference values as a param named 'p'
        model.name = self.model_name

        # Define Acados OCP
        ocp = AcadosOcp()
        ocp.model = model
        ocp.code_export_directory = self.code_export_directory

        # Dimensions
        nx = model.x.size()[0]  # 9 (position, velocity, euler)
        nu = model.u.size()[0]  # 4 (thrust, p, q, r)
        np_param = model.p.size()[0]  # 13 (p_ref, v_ref, euler_ref, u_ref)
        ny = cost_y_expr.size()[0]    # 13 (p_err, v_err, euler_err, u_err)
        ny_e = cost_y_expr_e.size()[0]  # 9 (p_err, v_err, euler_err)

        # Temporal parameters
        Tf = self.horizon
        N = self.num_steps
        ocp.solver_options.N_horizon = N
        ocp.solver_options.tf = Tf
        ocp.solver_options.qp_solver_cond_N = N

        # --- Cost function (NONLINEAR_LS with error-based expressions) ---
        ocp.cost.cost_type = 'NONLINEAR_LS'
        ocp.cost.cost_type_e = 'NONLINEAR_LS'

        # Cost weights (same as original, but now applied to errors)
        ref_cost = 1e3
        vel_cost = 1e1
        ang_cost = 1e1
        Q_mat = 2 * np.diag([ref_cost, ref_cost, ref_cost,  # position error
                            vel_cost, vel_cost, vel_cost,   # velocity error
                            ang_cost, ang_cost, 1e2])       # euler error (yaw weighted higher)

        ref_cost_e = 1e3
        vel_cost_e = 1e1
        ang_cost_e = 1e1
        Q_e = np.diag([ref_cost_e, ref_cost_e, ref_cost_e,
                       vel_cost_e, vel_cost_e, vel_cost_e,
                       ang_cost_e, ang_cost_e, 1e2])

        R_mat = np.diag([1e1, 1e3, 1e3, 1e2])  # thrust, p, q, r rates

        ocp.cost.W = block_diag(Q_mat, R_mat)  # 13x13
        ocp.cost.W_e = Q_e  # 9x9

        # Error-based cost expressions (output errors, not absolute states)
        ocp.model.cost_y_expr = cost_y_expr      # [p_err, v_err, euler_err, u_err]
        ocp.model.cost_y_expr_e = cost_y_expr_e  # [p_err, v_err, euler_err]

        # yref is ZERO because cost expression already outputs errors
        ocp.cost.yref = np.zeros(ny)    # 13D zeros
        ocp.cost.yref_e = np.zeros(ny_e)  # 9D zeros

        # Initialize parameters (will be updated at runtime)
        ocp.parameter_values = np.zeros(np_param)  # 13D: [p_ref, v_ref, euler_ref, u_ref]

        # Solver and integrator options
        ocp.solver_options.qp_solver = 'PARTIAL_CONDENSING_HPIPM'
        ocp.solver_options.hessian_approx = 'GAUSS_NEWTON'
        ocp.solver_options.integrator_type = 'ERK'

        use_RTI = True
        if use_RTI:
            ocp.solver_options.nlp_solver_type = 'SQP_RTI'
            ocp.solver_options.sim_method_num_stages = 4
            ocp.solver_options.sim_method_num_steps = 5
        else:
            ocp.solver_options.nlp_solver_type = 'SQP'

        # --- Constraints ---
        # Control bounds
        max_rate = 0.8
        max_thrust = 27.0
        min_thrust = 0.0
        ocp.constraints.lbu = np.array([min_thrust, -max_rate, -max_rate, -max_rate])
        ocp.constraints.ubu = np.array([max_thrust, max_rate, max_rate, max_rate])
        ocp.constraints.idxbu = np.array([0, 1, 2, 3])

        # Initial state constraint (will be updated at runtime)
        pos = np.array([0.1, 0.1, 0.1])
        vel = np.array([0.2, 0.01, 0.1])
        euler0 = np.array([0.1, -0.1, 0.04])
        x0 = np.hstack((pos, vel, euler0))
        ocp.constraints.x0 = x0

        return ocp

    def create_solver(self, generate: bool) -> AcadosOcpSolver:
        """Load the compiled solver, or generate and compile it first."""
        lib = os.path.join(self.code_export_directory, 'libacados_ocp_solver_*.so')
        generate = generate or not glob.glob(lib) or not os.path.exists(self.json_path)
        print(f"\n[acados] {'Generating and compiling' if generate else 'Loading compiled'} MPC (euler_err)...\n")
        ocp = self.build_ocp()
        if hasattr(ocp, 'code_gen_options'):  # acados >= 0.5.6
            ocp.code_gen_options.json_file = self.json_path
            return AcadosOcpSolver(ocp, generate=generate, build=generate, verbose=generate)
        return AcadosOcpSolver(ocp, json_file=self.json_path, generate=generate, build=generate,
                               verbose=generate)

    def set_tuning(self, weights=None, max_rate=None):
        """Change the cost weights or the body-rate limit [rad/s] without compiling again.

        weights: position, velocity, roll/pitch, yaw, thrust, roll/pitch rate, yaw rate. The
        published values are 1000, 10, 10, 100, 10, 1000, 100. As in build_ocp, the state
        weights count twice along the horizon and once at its end.
        """
        if weights is not None:
            pos, vel, tilt, yaw, thrust, rate, yaw_rate = weights
            q = np.array([pos] * 3 + [vel] * 3 + [tilt, tilt, yaw], dtype=float)
            W = np.diag(np.concatenate((2 * q, [thrust, rate, rate, yaw_rate])))
            for i in range(self.num_steps):
                self.ocp_solver.cost_set(i, 'W', W)
            self.ocp_solver.cost_set(self.num_steps, 'W', np.diag(q))
        if max_rate is not None:
            limits = self.ocp_solver.acados_ocp.constraints
            for i in range(self.num_steps):
                self.ocp_solver.constraints_set(i, 'lbu', np.array([limits.lbu[0]] + [-max_rate] * 3))
                self.ocp_solver.constraints_set(i, 'ubu', np.array([limits.ubu[0]] + [max_rate] * 3))

    def restart(self, x0, xd):
        """Forget the last iterate and start from the reference, with the vehicle at x0."""
        self.ocp_solver.reset()
        for i in range(self.num_steps):
            self.ocp_solver.set(i, 'x', np.asarray(xd)[i] if i else np.asarray(x0))
            self.ocp_solver.set(i, 'u', self.hover_ctrl)
        self.ocp_solver.set(self.num_steps, 'x', np.asarray(xd)[-1])

    def solve_mpc_control(self, x0, xd, last_u, nx, nu, verbose=False, u_ref_traj=None):
        """
        Solve the MPC optimization problem with error-based cost.

        Args:
            x0: Current state (9D) [p, v, euler]
            xd: Reference trajectory (N, 9) for each stage [p_ref, v_ref, euler_ref]
            last_u: Last control input for warm-start
            nx: State dimension (9)
            nu: Control dimension (4)
            verbose: Print solver statistics
            u_ref_traj: Optional feedforward control reference (N, 4) [f_N, roll_rate, pitch_rate, yaw_rate].
                        If None, hover control is used as reference for all stages.

        Returns:
            simU: Optimal control sequence (N, 4)
            simX: Predicted state trajectory (N+1, 9)
            status: Solver status (0 = success)
        """
        N = self.num_steps
        if xd.shape[0] != N:
            raise ValueError(f"Reference trajectory length {xd.shape[0]} != horizon steps {N}")

        ocp_solver = self.ocp_solver

        # Set initial state constraints
        ocp_solver.set(0, "lbx", x0)  # type: ignore
        ocp_solver.set(0, "ubx", x0)  # type: ignore

        # Warm start with last control
        ocp_solver.set(0, "u", last_u)  # type: ignore

        # Pack stage-wise reference parameters.
        #
        # The Acados model exposes a 13D parameter vector p at every stage:
        #   p = [p_ref(3), v_ref(3), euler_ref(3), u_ref(4)]
        #
        # The cost function then computes errors relative to these values:
        #   p_err    = p    - p_ref       (position error)
        #   v_err    = v    - v_ref       (velocity error)
        #   euler_err= euler- euler_ref   (attitude error, yaw is wrapped)
        #   u_err    = u    - u_ref       (control error)
        #
        # Stage cost = weighted sum of squared errors over all 13 dimensions.
        # Terminal cost = same but without the u_err term (9D).
        #
        # Feedforward enters through two of these four terms:
        #
        #  1. euler_ref (columns 6:9 of xd) — when feedforward is active these
        #     hold the physically correct roll/pitch/yaw that flat-output inversion
        #     predicts the trajectory needs.  This makes euler_err penalise
        #     deviation from the correct attitude rather than from flat hover.
        #
        #  2. u_ref — when u_ref_traj is provided it carries the feedforward
        #     control [df, dphi, dth, dpsi] at each stage.  Without feedforward
        #     u_ref = hover_ctrl = [m*g, 0, 0, 0], which biases the optimiser
        #     toward rest.  With feedforward it is biased toward the nominal
        #     control the trajectory demands, so the optimiser only needs to find
        #     the residual correction rather than the full control from scratch.
        #
        # The terminal stage repeats the last reference.
        u_ref = np.tile(self.hover_ctrl, (N, 1)) if u_ref_traj is None else np.asarray(u_ref_traj)
        params = np.hstack((np.asarray(xd)[:, 0:9], u_ref))
        params = np.vstack((params, params[-1:]))
        if hasattr(ocp_solver, 'set_flat'):   # one call instead of N + 1
            ocp_solver.set_flat('p', params.ravel())
        else:
            for i, param in enumerate(params):
                ocp_solver.set(i, 'p', param)

        # Solve the OCP
        status = ocp_solver.solve()  # type: ignore
        if verbose:
            self.ocp_solver.print_statistics()  # type: ignore

        if status != 0:
            raise Exception(f'acados returned status {status}.')

        # Extract solution
        if hasattr(ocp_solver, 'get_flat'):
            simX = ocp_solver.get_flat('x').reshape(N + 1, nx)
            simU = ocp_solver.get_flat('u').reshape(N, nu)
        else:
            simX = np.array([ocp_solver.get(i, 'x') for i in range(N + 1)])
            simU = np.array([ocp_solver.get(i, 'u') for i in range(N)])

        return simU, simX, status
