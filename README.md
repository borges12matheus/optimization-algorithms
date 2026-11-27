# Classical Optimization — Assignment 2

This project implements the optimization methods studied in the Classical Optimization master's course in the Graduate Program in Modeling and Optimization (PPGMO) at the Federal University of Catalão (UFCAT). It covers two hand-worked exercises and six computational comparisons involving unconstrained and constrained minimization. The assignment and the notebook are written in Portuguese. [Solution notebook](LISTA_02_OC.ipynb)

## Run the notebook

Use Python 3.10 and uv. From the directory containing `pyproject.toml`, run the commands below. The lockfile pins the computational dependencies, including NumPy, pandas, and Matplotlib. The Jupyter packages are supplied to the run separately.

```bash
uv sync --locked --inexact
uv run --locked --with jupyterlab --with ipykernel jupyter lab LISTA_02_OC.ipynb
```

In JupyterLab, select the Python 3 kernel and use **Restart Kernel and Run All Cells**. Run from the notebook directory because the first cell imports the optimization modules from the local `src/` directory. The saved notebook includes the plots and tables from a completed run.

To run the notebook from a terminal and save the executed copy separately, use the following command.

```bash
uv run --locked --with nbconvert --with ipykernel jupyter nbconvert \
  --to notebook --execute --ExecutePreprocessor.kernel_name=python3 \
  --output LISTA_02_OC.executed.ipynb LISTA_02_OC.ipynb
```

## Exercises and methods

| Exercise | Problem | Methods |
| --- | --- | --- |
| 1 | Two-variable positive-definite quadratic | Two conjugate-direction iterations with exact line search |
| 2 | Separable cubic | Two Newton iterations with unit steps from `(2, 2)`, toward the local minimum at `(1, 1)` |
| 3 | Two-variable quadratic | Random search, Powell, steepest descent, and simulated annealing from a common starting point |
| 4 | Two-variable Rosenbrock function | Fletcher–Reeves conjugate gradients, DFP, BFGS, and a genetic algorithm |
| 5 | Three-variable quadratic | Newton, steepest descent, random search, and artificial bee colony |
| 6 | Quadratic with one equality and two nonnegativity constraints | Random search with an exterior penalty, Powell with an interior penalty, Newton with an augmented Lagrangian, and a genetic algorithm with an L1 penalty |
| 7 | Three-variable quadratic with an affine equality and a disk inequality | Steepest descent with an exterior penalty, DFP with an extended interior penalty, conjugate gradients with an augmented Lagrangian, and the firefly algorithm with an L1 penalty |
| 8 | Exponential-quadratic objective with a parabolic equality and a linear inequality | BFGS with an exterior penalty, Powell with an interior penalty, Newton with an augmented Lagrangian, simulated annealing with an L1 penalty, and artificial bee colony with an L1 penalty |

The second exercise follows two Newton steps from the specified initial point. The cubic objective is unbounded below on the full plane.

## Implementation

| Module | Implementation |
| --- | --- |
| [`busca_unidimensional.py`](src/busca_unidimensional.py) | Golden-section and Fibonacci interval reduction. The adaptive golden-section search brackets a descending step before contracting the interval. Powell uses the bilateral option in the constrained exercises. |
| [`powell.py`](src/powell.py) | Derivative-free line searches along a set of directions, updated using the displacement over each cycle. |
| [`maxima_descida.py`](src/maxima_descida.py) | Steepest descent takes a step along the negative gradient. |
| [`direcoes_conjugadas.py`](src/direcoes_conjugadas.py) | Fletcher–Reeves uses the ratio of successive squared gradient norms to update the search direction. |
| [`newton.py`](src/newton.py) | Solves the Hessian system for the Newton direction and passes that direction to the line search. |
| [`metrica_variavel.py`](src/metrica_variavel.py) | Updates an inverse-Hessian approximation from successive steps and gradient differences. The parameter `theta` selects Davidon–Fletcher–Powell (DFP) at `0` and Broyden–Fletcher–Goldfarb–Shanno (BFGS) at `1`. |
| [`busca_aleatoria.py`](src/busca_aleatoria.py) | Draws uniform samples inside a bounded box and records the best point found. |
| [`recozimento_simulado.py`](src/recozimento_simulado.py) | Uses bounded random perturbations, temperature-dependent acceptance of uphill moves, and geometric cooling for two-variable problems. |
| [`geneticos.py`](src/geneticos.py) | Uses binary encoding for two variables, roulette-wheel selection, single-point crossover, and bit-flip mutation. The history tracks the best solution found across generations. |
| [`colonia_abelhas.py`](src/colonia_abelhas.py) | Artificial bee colony explores food sources with employed and onlooker bees. Scouts replace sources that have stopped improving. |
| [`colonia_vagalumes.py`](src/colonia_vagalumes.py) | Fireflies move toward better solutions using distance-dependent attraction and a decaying random perturbation. |
| [`diferencas_finitas.py`](src/diferencas_finitas.py) | Central finite differences approximate gradients and Hessians of the penalized subproblem objectives. |
| [`penalidades.py`](src/penalidades.py) | Outer iterations update penalty or barrier coefficients and multipliers while reusing the selected optimizer. |

The multidimensional optimizers return `(x, fx, n_eval, history)`. History rows contain the iteration index, coordinates, and objective value used by the optimizer. The notebook recomputes the original objective at the recorded points for the constrained exercises. For methods that track an incumbent, the history shows the best point found so far.

### Constraint handling

The notebook uses the convention $g_i(x) \leq 0$ for inequalities and $h_j(x) = 0$ for equalities.

- **Exterior penalty (`mfpe`).** Adds a weighted sum of squared equality residuals and squared positive inequality violations. The weight grows over the outer iterations.
- **Interior penalty (`mfpi`).** Powell uses the inverse barrier on strictly feasible inequalities and a quadratic penalty for equalities. The barrier weight decreases as the equality penalty grows. The module also supports a logarithmic barrier.
- **Extended interior penalty (`mfpie`).** Continues the inverse barrier linearly near and beyond the inequality boundary. This gives DFP a finite subproblem objective at infeasible inequality values.
- **Augmented Lagrangian (`mmla`).** Combines multiplier terms with quadratic penalties. The outer loop updates the multipliers, keeps inequality multipliers nonnegative, and caps the penalty coefficient.
- **L1 penalty.** The notebook adds five times the sum of the absolute equality residuals and positive inequality violations for the genetic algorithm, fireflies, simulated annealing, and artificial bee colony in Exercises 6–8.

Several runs use a change of coordinates with a scaled equality residual as one search coordinate. That coordinate can vary during optimization. The notebook reports points and evaluates feasibility in the original coordinates.

## Results and verification

The comparison tables report the final point, original objective, iterations, objective evaluations, and errors relative to the reference solution. Constrained tables also report outer stages, maximum equality and inequality residuals, the number of violated constraints at the final point, and the number of infeasible iterates in the recorded history. Objective evaluation counts cover the optimization calls, including finite-difference evaluations where used, and exclude later plotting and reporting.

The gradient-based methods use gradient tolerances and iteration caps. Powell monitors the displacement over a cycle. The stochastic methods use seeded runs with sample, generation, or cycle limits. Simulated annealing also stops at a minimum temperature. The constrained outer loops monitor changes in the penalized objective, feasibility, and method-specific conditions. The runs use outer tolerances of `1e-4` for exterior penalties, `1e-5` for interior and extended interior penalties, and `1e-6` for the augmented Lagrangian. The notebook lists the stopping rules alongside the results.

| Exercise | Reference point | Reference objective |
| --- | --- | ---: |
| 3 | `(16/7, -18/7)` | `-25/7` |
| 4 | `(1, 1)` | `0` |
| 5 | `(0.575, 0.150, -0.025)` | `-0.2875` |
| 6 | `(2, 1)` | `5` |
| 7 | `(17/22, 4/22, 1/22)` | `-9/44` |
| 8 | Approximately `(0.756019, 0.571565)` | Approximately `6.000771` |

The notebook derives the last three references from the objectives and constraints printed in the assignment and documents the differences from the supplied reference values. In the saved run, all 13 constrained methods finish with zero residuals above the reporting tolerance of `1e-4`. Small residuals below that tolerance can still yield an objective value slightly below the exact constrained minimum. The comparison describes performance for the selected initial points, search bounds, tolerances, and seeds. [Solution notebook](LISTA_02_OC.ipynb)

## Figures for the report

The local `figures/` directory holds 32 PNG exports at 300 dpi. Files follow the naming pattern `questao_<exercise>_<plot>.png`, for example `questao_6_viabilidade.png`. Report exports are ignored by Git. The notebook retains the displayed computational plots.

| File suffix | Contents |
| --- | --- |
| `nivel`, `nivel_x1_x3`, `nivel_x2_x3` | Objective contours, including coordinate slices for the three-variable problems. In constrained plots, solid black lines mark equalities and dashed black lines mark inequality boundaries. |
| `superficie` | Objective surface or a two-coordinate slice of a three-variable objective. |
| `convergencia` | Absolute error in the original objective relative to its reference value, on a logarithmic scale. |
| `gradiente` | Gradient norm history for the Rosenbrock comparison in Exercise 4. |
| `trajetoria_3d` | Recorded paths through the three decision variables in Exercises 5 and 7. |
| `viabilidade` | Largest constraint violation at each recorded iterate in Exercises 6–8. |

For a new export, save the Matplotlib figure before the plotting helper calls `plt.show()`. Use `fig.savefig(path, dpi=300, bbox_inches="tight")` and the naming pattern above. The contour and surface figures for Exercises 1 and 2 use the analytical iteration points recorded in their notebook sections.

## Author and contact

Matheus Borges - Data Science & AI Research

- [Lattes CV](http://lattes.cnpq.br/6344448246000027)
- [borgesmatheus1201@gmail.com](mailto:borgesmatheus1201@gmail.com)
