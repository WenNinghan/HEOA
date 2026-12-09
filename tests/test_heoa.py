from __future__ import annotations

import math
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pytest

from heoa_repro import heoa_core, heoa_truss_repro, heoa_visual


def test_matplotlib_agg_backend():
    assert matplotlib.get_backend().lower() == "agg"


def test_dead_functions_removed():
    assert not hasattr(heoa_truss_repro, "fitness_with_penalty")
    assert not hasattr(heoa_truss_repro, "_constraint_grid")


def test_unified_core_operators_shared():
    for name in (
        "logistic_chaos_init",
        "levy_flight",
        "exploration_step",
        "leader_step",
        "explorer_step",
        "follower_step",
        "loser_step",
    ):
        assert getattr(heoa_visual, name) is getattr(heoa_core, name)
        assert getattr(heoa_truss_repro, name) is getattr(heoa_core, name)


@pytest.mark.parametrize(
    "bench_name",
    ["sphere", "rastrigin", "ackley", "griewank", "rosenbrock", "shifted_sphere"],
)
def test_heoa_visual_zero_overflow_all_benchmarks(bench_name):
    func, bound = heoa_visual.BENCHMARKS[bench_name]
    lb = np.full(2, bound[0], dtype=float)
    ub = np.full(2, bound[1], dtype=float)
    cfg = heoa_visual.HEOAConfig(n_pop=30, max_iter=80, seed=0, snapshot_every=20)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_best, f_best, history = heoa_visual.heoa_optimize(func, 2, lb, ub, cfg)

    runtime_warnings = [w for w in caught if issubclass(w.category, RuntimeWarning)]
    assert runtime_warnings == [], f"Unexpected RuntimeWarnings on {bench_name}: {runtime_warnings}"
    assert np.all(np.isfinite(x_best))
    assert math.isfinite(f_best)
    assert np.all(np.isfinite(history["best_f"]))
    assert np.all(np.isfinite(history["mean_f"]))
    assert np.all((x_best >= lb) & (x_best <= ub))
    assert history["n_obj_evals"] == cfg.n_pop * (cfg.max_iter + 1)


def test_explorer_and_leader_extreme_guards():
    rng = np.random.default_rng(42)
    # Extreme wide box and shifted box with rank=1 must never overflow
    for lb_val, ub_val in [(-600.0, 600.0), (1000.0, 1001.0)]:
        lb = np.array([lb_val, lb_val])
        ub = np.array([ub_val, ub_val])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            x_new = heoa_core.explorer_step(lb.copy(), ub.copy(), rank=1, lb=lb, ub=ub, rng=rng)
        assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
        assert np.all(np.isfinite(x_new))
        assert np.all((x_new >= lb) & (x_new <= ub))

    # Zero draw in leader_step must not divide by zero
    class _ZeroRng:
        def random(self, size=None):
            return 0.0 if size is None else np.zeros(size)

        def normal(self, loc=0.0, scale=1.0, size=None):
            return np.zeros(size)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        x_l = heoa_core.leader_step(
            np.array([0.5, 0.5]),
            omega=0.2,
            t=10,
            max_iter=100,
            a=0.6,
            lb=np.zeros(2),
            ub=np.ones(2),
            rng=_ZeroRng(),
        )
    assert [w for w in caught if issubclass(w.category, RuntimeWarning)] == []
    assert np.all(np.isfinite(x_l))


def test_rank_population_matches_deb_rules_and_is_better():
    # Candidate 0: infeasible, huge violation=5.0, tiny objective=1.0
    # Candidate 1: infeasible, small violation=0.5, huge objective=999.0
    # Candidate 2: feasible, objective=300.0
    # Candidate 3: feasible, objective=265.0
    f_raw = np.array([1.0, 999.0, 300.0, 265.0])
    violations = np.array([5.0, 0.5, 0.0, 0.0])

    # Even with penalty=1.0 (where fit[0]=6.0 < fit[1]=999.5), Deb rules must rank
    # feasible first (3 then 2), then infeasible strictly by violation (1 then 0).
    order = heoa_truss_repro.rank_population(f_raw, violations, penalty=1.0, eps=0.0)
    assert order.tolist() == [3, 2, 1, 0]

    # All infeasible case must still sort strictly by violations
    order_inf = heoa_truss_repro.rank_population(f_raw[:2], violations[:2], penalty=1.0, eps=0.0)
    assert order_inf.tolist() == [1, 0]

    # Consistency check with is_better along the ranked sequence
    for prev_i, next_i in zip(order[:-1], order[1:]):
        assert not heoa_truss_repro.is_better(
            violations[next_i], f_raw[next_i], violations[prev_i], f_raw[prev_i], eps=0.0
        )


def test_select_best_run_index_feasibility_first():
    synthetic = [
        {"x": [0.0, 0.0], "f": 0.0, "g": [10.0, 0.0, 0.0], "feasible": False},
        {"x": [0.80, 0.40], "f": 266.2, "g": [-0.01, -1.4, -0.5], "feasible": True},
        {"x": [0.79, 0.41], "f": 263.9, "g": [-0.001, -1.46, -0.53], "feasible": True},
    ]
    assert heoa_truss_repro.select_best_run_index(synthetic) == 2

    all_infeasible = [
        {"x": [0.1, 0.1], "f": 38.0, "g": [5.0, 1.0, 0.0], "feasible": False},
        {"x": [0.7, 0.4], "f": 250.0, "g": [0.2, -1.0, -0.5], "feasible": False},
    ]
    assert heoa_truss_repro.select_best_run_index(all_infeasible) == 1


def test_best_violation_and_penalized_fitness_consistency():
    # Stress case from audit report: repair=False, low penalty=1.0 so penalty_t adapts
    res = heoa_truss_repro.heoa_truss(
        N=20,
        Maxiter=40,
        seed=0,
        trace=True,
        penalty=1.0,
        penalty_min=1.0,
        repair=False,
        explore_feasible_prob=0.0,
    )
    hist = res["history"]
    assert len(hist["best_x"]) == 40
    for t in range(40):
        bx = np.array(hist["best_x"][t], dtype=float)
        expected_viol = heoa_truss_repro.constraint_violation(bx)
        expected_raw = heoa_truss_repro.truss_objective(bx)
        expected_pen = expected_raw + hist["penalty"][t] * expected_viol
        assert hist["best_violation"][t] == pytest.approx(expected_viol, abs=1e-12)
        assert hist["best_f_raw"][t] == pytest.approx(expected_raw, rel=1e-12)
        assert hist["best_f"][t] == pytest.approx(expected_pen, rel=1e-12)


def test_exact_fe_accounting_no_redundant_double_eval(monkeypatch):
    counts = {"obj": 0, "constr": 0}
    orig_obj = heoa_truss_repro.truss_objective
    orig_constr = heoa_truss_repro.truss_constraints

    def wrapped_obj(x):
        counts["obj"] += 1
        return orig_obj(x)

    def wrapped_constr(x):
        counts["constr"] += 1
        return orig_constr(x)

    monkeypatch.setattr(heoa_truss_repro, "truss_objective", wrapped_obj)
    monkeypatch.setattr(heoa_truss_repro, "truss_constraints", wrapped_constr)

    # Without repair / feasible sampling: exact nominal budget N * (Maxiter + 1)
    res_no_rep = heoa_truss_repro.heoa_truss(
        N=20, Maxiter=20, seed=1, repair=False, explore_feasible_prob=0.0
    )
    assert res_no_rep["n_obj_evals"] == counts["obj"] == 20 * 21
    assert res_no_rep["n_constraint_evals"] == counts["constr"]

    # With repair enabled: n_obj_evals still strictly nominal, n_constraint_evals matches exact calls
    counts["obj"] = 0
    counts["constr"] = 0
    res_rep = heoa_truss_repro.heoa_truss(N=20, Maxiter=20, seed=2, repair=True, repair_tries=6)
    assert res_rep["n_obj_evals"] == counts["obj"] == 20 * 21
    assert res_rep["n_constraint_evals"] == counts["constr"]
    assert res_rep["n_constraint_evals"] > res_rep["n_obj_evals"]


def test_three_bar_truss_kkt_optimality_and_solver_feasibility():
    # Exact analytical KKT solution for the 3-bar truss problem (L=100, P=2, sigma=2)
    x1_star = (3.0 + math.sqrt(3.0)) / 6.0
    x2_star = 1.0 / math.sqrt(6.0)
    x_star = np.array([x1_star, x2_star], dtype=float)
    f_star = 100.0 * math.sqrt(2.0) * (1.0 + math.sqrt(3.0) / 2.0)

    assert heoa_truss_repro.truss_objective(x_star) == pytest.approx(f_star, abs=1e-9)
    g_star = heoa_truss_repro.truss_constraints(x_star)
    # Active constraint g1(x*) == 0, strictly inactive g2, g3 < 0
    assert abs(g_star[0]) < 1e-10
    assert g_star[1] < -1.0
    assert g_star[2] < -0.5

    # Numerical KKT stationarity: grad f(x*) + lambda_1 * grad g1(x*) == 0, lambda_1 > 0
    grad_f = np.array([2.0 * math.sqrt(2.0) * 100.0, 100.0])
    h = 1e-7
    grad_g1 = np.array([
        (heoa_truss_repro.truss_constraints(x_star + [h, 0.0])[0]
         - heoa_truss_repro.truss_constraints(x_star - [h, 0.0])[0]) / (2.0 * h),
        (heoa_truss_repro.truss_constraints(x_star + [0.0, h])[0]
         - heoa_truss_repro.truss_constraints(x_star - [0.0, h])[0]) / (2.0 * h),
    ])
    lam1 = -grad_f[0] / grad_g1[0]
    assert lam1 > 0.0
    assert np.allclose(grad_f + lam1 * grad_g1, 0.0, atol=1e-5)

    # Solver run must converge to a strictly feasible point within 1% of f_star
    res = heoa_truss_repro.heoa_truss(N=50, Maxiter=120, seed=0)
    assert res["feasible"] is True
    assert max(res["g"]) <= 1e-9
    assert res["f"] >= f_star - 1e-6
    assert res["f"] < f_star * 1.01


def test_dynamic_switch_labels_and_raw_opt_in_plots(tmp_path: Path, monkeypatch):
    captured_texts = []
    orig_finalize = heoa_truss_repro._finalize_journal_figure

    def spy_finalize(fig):
        for ax in fig.axes:
            for t in ax.texts:
                captured_texts.append(t.get_text())
            leg = ax.get_legend()
            if leg is not None:
                for t in leg.get_texts():
                    captured_texts.append(t.get_text())
        for leg in fig.legends:
            for t in leg.get_texts():
                captured_texts.append(t.get_text())
        return orig_finalize(fig)

    monkeypatch.setattr(heoa_truss_repro, "_finalize_journal_figure", spy_finalize)

    # Maxiter=80 -> dynamic switch = 20 (NOT hardcoded 75!)
    res = heoa_truss_repro.heoa_truss(N=20, Maxiter=80, seed=0, trace=True)
    # Inject artificial penalty into best_f[-1] to verify plot_convergence uses raw_best[-1]
    hist = dict(res["history"])
    hist["best_f"] = list(hist["best_f"])
    hist["best_f"][-1] = 999999.0
    raw_final = heoa_truss_repro.truss_objective(hist["best_x"][-1])

    heoa_truss_repro.plot_convergence(hist, 80, tmp_path / "conv.png")
    heoa_truss_repro.plot_population_snapshots(res["snapshots"], res["bounds"], tmp_path / "pop.png")
    heoa_truss_repro.plot_heoa_report(hist, 80, res["bounds"], res["params"], tmp_path / "rep.png")

    joined = "\n".join(captured_texts)
    assert "20" in joined
    assert "75" not in joined
    assert f"{raw_final:.4f}" in joined
    assert "999999.0000" not in joined
    assert (tmp_path / "conv.png").exists()
    assert (tmp_path / "pop.png").exists()
    assert (tmp_path / "rep.png").exists()

    # Also verify heoa_visual dynamic switch label (max_iter=80 -> switch=20)
    vis_texts = []
    orig_vis_finalize = heoa_visual._finalize_journal_figure

    def spy_vis_finalize(fig):
        for ax in fig.axes:
            for t in ax.texts:
                vis_texts.append(t.get_text())
        return orig_vis_finalize(fig)

    monkeypatch.setattr(heoa_visual, "_finalize_journal_figure", spy_vis_finalize)
    func, bound = heoa_visual.BENCHMARKS["rastrigin"]
    lb, ub = np.full(2, bound[0]), np.full(2, bound[1])
    _, _, vis_hist = heoa_visual.heoa_optimize(
        func, 2, lb, ub, heoa_visual.HEOAConfig(n_pop=20, max_iter=80, seed=0, snapshot_every=20)
    )
    heoa_visual.plot_results_2d(func, lb, ub, vis_hist, tmp_path / "vis", "Rastrigin")
    vis_joined = "\n".join(vis_texts)
    assert "20" in vis_joined
    assert "75" not in vis_joined
