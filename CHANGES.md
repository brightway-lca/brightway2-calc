# `bw2calc` Changelog

## Unreleased

* Fix `LCA.to_dataframe()` raising `KeyError: 'row_id'` when no entries are left to annotate, e.g. for an impact category with a score of zero, or when no entry is above the `fraction` cutoff. It now returns an empty dataframe with the usual columns, as it already did with `annotate=False`. The `row_id` and `col_id` columns of an empty dataframe are now integers instead of floats

## 4.2.0 (2026-11-30)

* [#184](https://github.com/brightway-lca/brightway2-calc/issues/184): `CalculationConfig(iterative_refinement=False)` now also turns off PARDISO's iterative refinement (`iparm[7] = 0`), in the same places as UMFPACK's. With MKL before 2025.1, PARDISO still refines when pivots were perturbed, and MKL 2024 and older refine only then by default, so the setting changes nothing there

## 4.1.0 (2026-11-30)

* [#192](https://github.com/brightway-lca/brightway2-calc/issues/192): An exception raised by `iter_solver` or `fallback_solver` of `IterativeLCA` and `FastScoresOnlyMultiLCA` is now a failure of that stage, and the next stage (in the end the direct solver) runs, as for a solver which doesn't converge; before, it stopped the calculation, and with it a Monte Carlo run. Some solvers signal failure this way, e.g. MINRES raises `ValueError: indefinite preconditioner`. A `TypeError` still propagates, as it usually means the solver has the wrong signature. The exception is logged as a debug message on the `bw2calc` logger, and when a stage is skipped after `max_consecutive_failures` failures of which the last was an exception, as a warning instead of an info message, as a solver which always raises is often a bug
* [#188](https://github.com/brightway-lca/brightway2-calc/issues/188): The adjoint direction of `FastScoresOnlyMultiLCA` checks each impact category by its estimated relative forward error, `||A^-T r|| / ||y||` for the residual `r`, i.e. the size of one step of iterative refinement with the same factorization, instead of its relative residual `||r|| / ||b||`. The relative residual rejected accurate solutions of badly scaled matrices: on ecoinvent 3.13 cutoff, with technosphere entries up to 2.3e10, 31 of 644 ecoinvent impact categories had relative residuals above the tolerance of 1e-8 (up to 2.9e-7), and raised `InaccurateSolution`, although the scores are accurate to about 1e-10; their estimated forward errors are at most 2e-14. The estimate costs one more solve per impact category with the existing factorization. New `adjoint_max_error` argument, default 1e-6 like `max_error` of `IterativeLCA`; `None` turns the check off. `residual_tolerance` is deprecated and sets `adjoint_max_error`. New `bw2calc.utils.estimate_forward_error`; `relative_residual` is kept, but no longer used
* [#199](https://github.com/brightway-lca/brightway2-calc/issues/199): `GlobalIndexFilter` raises the new `SharedIndicesArray` when two characterization groups share one indices array object but have different `global_index` values (`None` against a value counts as different). The filter finds a group by its indices array, so before, the value of the group registered last was used for both, without error. This can only happen with datapackages built in memory from the same array; arrays loaded from disk are separate objects. Registering the same array again with the same value, e.g. the same package twice, is still fine
* NumPy 2 is now the minimum version (`numpy >=2`), as in `bw_processing` 2.0. The floors CI job tested NumPy 1.23.2, whose bundled OpenBLAS returned wrong results from `np.linalg.solve` on some GitHub runners (0.4% off on a matrix with condition number 5), so tests failed intermittently. `pandas >=2.2.2` and `scipy >=1.13` are the first releases that work with NumPy 2, and are raised with it
* Raise the minimum versions of `bw_processing` to 2.0, `matrix_utils` to 1.0, and `stats_arrays` to 5.0.1, their latest releases, which all require NumPy 2. As matrix_utils >= 0.10 is now always installed, `derive_group_seeds` no longer checks the matrix_utils version, and `bw2calc.calculation_config.MU_DERIVE_GROUP_SEEDS` is removed
* [#184](https://github.com/brightway-lca/brightway2-calc/issues/184): New `CalculationConfig.direct_solver` chooses the sparse direct solver: `"auto"` (default), `"pardiso"`, `"umfpack"`, `"klu"`, or `"superlu"`. `"auto"` uses the first installed of PARDISO, UMFPACK, KLU, and SuperLU, so nothing changes unless pyklu is installed and PARDISO and UMFPACK aren't. Choosing a solver which isn't installed raises the new `SolverNotAvailable` (an `ImportError`) at the first solve. The choice applies to every direct solve: `lci` with and without `factorize=True`, `MultiLCA`, `invert_technosphere_matrix`, `FastSupplyArraysMixin`, both directions of `FastScoresOnlyMultiLCA`, the reference and fallback solves of `IterativeLCA`, and the static system of `PartitionedMonteCarloLCA`. Thanks @simonvanlierde
* [#211](https://github.com/brightway-lca/brightway2-calc/issues/211): With `direct_solver="umfpack"`, solves with more than one right-hand side, as in `MultiLCA.lci` and `invert_technosphere_matrix`, now use UMFPACK: they factorize once with `lu_solver` and solve each column, with iterative refinement. Before, they called `scipy.sparse.linalg.spsolve(..., use_umfpack=True)`, which silently uses SuperLU when the right-hand side is a matrix. On a synthetic 15,000 x 15,000 matrix with 50 right-hand sides, this took 21 s instead of 181 s
* KLU, via [pyklu](https://pypi.org/project/pyklu/), is a new optional direct solver, for computers without PARDISO, such as Apple Silicon Macs. Install it with `pip install bw2calc[solvers]`; pyklu has wheels for macOS, Windows, and Linux on x86_64, but not Linux on ARM. On ecoinvent 3.12 cutoff, on an Apple Silicon Mac with one BLAS thread, KLU factorized in 1.4 s and solved in 4 ms, SuperLU in 3.6 s and 14 ms, and UMFPACK in 0.6 s and 20 ms (with iterative refinement). pyklu doesn't report a failed factorization, so `lu_solver` checks one solve, and raises a `RuntimeError` for a singular matrix, as SuperLU does
* `FastSupplyArraysMixin` and `FastScoresOnlyMultiLCA` now run with KLU, and with SuperLU if it is chosen explicitly with `direct_solver="superlu"`; with `"auto"`, they still refuse to fall back to SuperLU, which is much slower. The "Using UMFPACK" warning of `FastScoresOnlyMultiLCA` now names the solver it uses, and is no longer given when UMFPACK is installed but PARDISO is used
* `bw2calc.utils.lu_solver` has new `solver` and `transpose` arguments, and new `bw2calc.utils.resolve_direct_solver`. `FastScoresOnlyMultiLCA.solve_adjoint` with UMFPACK now uses `lu_solver(transpose=True)`, which factorizes the same matrix as before with UMFPACK's 64-bit index variant, instead of `scipy.sparse.linalg.factorized`
* [#202](https://github.com/brightway-lca/brightway2-calc/issues/202): `FastScoresOnlyMultiLCA` can solve the forward direction iteratively, as `IterativeLCA` does: new `linear_solver` argument, `"direct"` (default, as before), `"iterative"`, or `"auto"`, which uses the iterative solver for Monte Carlo and other iterated calculations with fewer than `iterative_demand_threshold` (default 8) demands. Each demand is warm-started from its own solution in the previous iteration, and the preconditioner and reference factorization are shared by all demands, with the forward error check and fallback stages of `IterativeLCA`. The other arguments of `IterativeLCA` (`iter_solver`, `rtol`, `max_error`, ...) are accepted too. Failures of the iterative stages are counted per demand, a draw which needs the direct fallback is factorized once for all demands, and `calculate_supply_arrays` with other demands doesn't use or change the warm starts. The iterative solver doesn't need PARDISO or UMFPACK. The solving machinery of `IterativeLCA` moved to the new `IterativeSolverMixin`, which both classes use
* New public `reset_reference()` on `IterativeLCA` and `FastScoresOnlyMultiLCA` drops the reference factorization, so that the next solve is direct and becomes the new reference, e.g. after a rejected Monte Carlo draw became the reference. Use it instead of the private `_clear_reference()`
* Copies of `IterativeLCA` and `FastScoresOnlyMultiLCA` (`copy.copy`) no longer share the reference factorization, which with pypardiso was freed when the original was garbage collected; a copy builds its own on its first solve
* `FastSupplyArraysMixin` with pypardiso now factorizes with the object's own solver instead of a new `PyPardisoSolver` per call. Its state, e.g. `iparm[13]` (perturbed pivots, a sign of a singular draw), can be read after a solve, MKL memory isn't allocated again in every Monte Carlo iteration, and the factorization is released by `next()` like other direct solves
* [#201](https://github.com/brightway-lca/brightway2-calc/issues/201): Technosphere entries which cancel to round-off residue are set to exactly zero. When several exchanges share a technosphere position and are meant to cancel, e.g. 1.0 - 0.7 - 0.2 - 0.1, matrix_utils sums them to about 1e-17, which neither PARDISO nor UMFPACK sees as singular, so the solve returned supplies near 1e16 without warning, also in Monte Carlo draws. Each entry is compared to its gross, the summed magnitudes of the values that built it, following the `sum_intra_duplicates` and `sum_inter_duplicates` settings of the datapackages. With the default `CalculationConfig.cancellation_tolerance` of `"round-off"`, an entry is set to zero if its net value is at most `(n - 1) * eps * gross` for `n` values, i.e. only if it can be explained by the round-off error of the sum; a real net value, however small, is kept. A float instead sets entries to zero whose net value is at most that fraction of their gross (must be less than 1), which also catches values that don't cancel exactly because of errors made before they were stored, but drops small real values too. `None` turns it off. This runs in `load_lci_data` and after each Monte Carlo iteration of `LCA` and `MultiLCA`, before `after_matrix_iteration`; the entries stay stored, so the sparsity pattern doesn't change. The ids of the products of the entries set to zero are in `cancelled_products`; `PartitionedMonteCarloLCA` uses the same tolerance for its static system, and its `cancelled_products` also has the products of that system. Entries with an infinite value are never set to zero. **Behavior change**: a matrix that only seemed non-singular because of such residue is now singular, so the solver raises or warns instead of returning nonsense. New `bw2calc.utils.snap_cancelled_entries`

## 4.0.0 (2026-11-27)

* Characterization factors are filtered to the global location of each resource group, with that group's own `global_index`, instead of one value for all of them. LCIA datapackages processed in projects whose global location has different ids (e.g. a project whose `config.global_location` is another location, or methods from another project's file) can now be used together: `LCA` and `MultiLCA` no longer raise `InconsistentGlobalIndex`. A row whose location is the global location of another package is no longer kept. Groups without a `global_index` are not filtered, also when other groups have one; before, such a mix raised `InconsistentGlobalIndex`. New `bw2calc.utils.GlobalIndexFilter`, a `custom_filter` for matrix_utils which finds the group by its indices array; the datapackages are registered as they pass through `GlobalIndexFilter.through(packages)` to matrix_utils (or all at once with `global_index_filter(packages)`). An indices array which the filter doesn't know raises the new `UnknownIndicesArray`, instead of being used unfiltered, which would add regionalized factors to the global ones. `consistent_global_index` and `InconsistentGlobalIndex` are kept, but no longer used. `load_lcia_data` of `LCA` and `MultiLCA` now accepts a generator as `data_objs`; before, it was exhausted before the matrix was built. See [brightway2-data #331](https://github.com/brightway-lca/brightway2-data/issues/331)
* [#189](https://github.com/brightway-lca/brightway2-calc/issues/189): New `CalculationConfig` object (and `MatrixConfig` for per-matrix overrides) for how matrices are built and sampled. Pass it as `calculation_config` to `LCA`, `MultiLCA`, and `PartitionedMonteCarloLCA` (a dict also works). It holds `use_arrays`, `use_distributions`, the RNG `seed`, `derive_group_seeds`, and `matrices`, which replaces `selective_use` and can also set a separate `seed` or `derive_group_seeds` per matrix. A per-matrix `seed` or `derive_group_seeds` explicitly set to `None` overrides the global value with `None`. `calculation_config` is keyword-only. `derive_group_seeds` is passed to matrix_utils (>= 0.10, [matrix_utils #52](https://github.com/brightway-lca/matrix_utils/pull/52)), which by default now derives a separate RNG seed for each resource group, so a single seed no longer makes the technosphere and biosphere (or other groups) draw identical samples. **A given seed therefore gives different samples with matrix_utils >= 0.10**; set `derive_group_seeds=False` for the old behaviour
* The `seed_override`, `use_arrays`, `use_distributions`, and `selective_use` arguments of `LCA`, `MultiLCA`, their subclasses, and `PartitionedMonteCarloLCA` are deprecated in favour of `calculation_config`, and raise a `DeprecationWarning` when given (anything but `None`, so also `use_distributions=False`). Passing one of them together with `calculation_config` raises a `ValueError`, even if the values agree. The attributes of the same names still work, and read from and write to `calculation_config`; changing the dict returned by `selective_use` in place has no effect
* Python 3.11 is now the minimum supported version; 3.9 and 3.10 have reached end of life, and CI already tested only 3.11 and later. See [brightway2 #92](https://github.com/brightway-lca/brightway2/issues/92)
* Set minimum versions for dependencies that fail to install or import below them: `numpy >=1.23.2`, `pandas >=1.5.0`, `pydantic >=2`, `scipy >=1.11`, `stats_arrays >=0.5.1`, `threadpoolctl >=3.0.0`, and `xarray >=2023.9.0`, the first release that works with NumPy 2. `fsspec >=2023.3.0` is the floor `bw_processing` sets
* [#184](https://github.com/brightway-lca/brightway2-calc/issues/184): New `refine` argument of `lu_solver`; `refine=False` turns off UMFPACK's iterative refinement, which makes repeated solves about 3x faster with reference BLAS or OpenBLAS, at the cost of some accuracy on badly scaled matrices. Iterative refinement stays on by default. The new `CalculationConfig(iterative_refinement=False)` passes `refine=False` for `lci(factorize=True)` and every later solve which reuses that factorization, and for `FastSupplyArraysMixin`; solves without `factorize=True`, `FastScoresOnlyMultiLCA.solve_adjoint`, and the reference solves of `IterativeLCA` are still always refined

## 3.1.0 (2026-10-18)

* [#177](https://github.com/brightway-lca/brightway2-calc/issues/177): `IterativeLCA`'s Jacobi preconditioner now divides by the production amounts `A[p(j), j]`, where `p(j)` is the row of the reference product of column `j`, taken from the reference exchange flags (bw_processing `reference_array`). Before, it divided by the diagonal, which for databases with separate product nodes holds arbitrary entries or zeros, so iterative solves silently fell back to the slower stages. On BAFU 2026 v1 with separate product ids, Monte Carlo went from 122 ms to 44 ms per iteration, the same as with shared ids. A new `jacobi_pairing` argument (`"auto"`, `"reference"`, or `"diagonal"`) chooses the pairing; `"auto"` falls back to the diagonal, as before, if the flags are missing or don't pair every column with a unique row; missing flags give a warning to update bw2data. `preconditioner_source` tells which one was used. Requires bw_processing >= 1.6 and matrix_utils >= 0.9
* Add `bw2calc.utils.reference_entries` and `bw2calc.utils.production_pivot_map`, and the `InvalidReferenceFlags` error
* [#176](https://github.com/brightway-lca/brightway2-calc/issues/176): Without PARDISO, factorize the transposed technosphere matrix and solve the transposed system, as `spsolve` already does, instead of factorizing the technosphere matrix itself, which has much more fill-in. On ecoinvent 3.9 cutoff, single-threaded, factorizing went from 52 s to 1.7 s with SuperLU, and from 3.2 s to 0.3 s with UMFPACK, and each solve with the factorization is faster too. This speeds up the first `IterativeLCA` solve, which was 5x slower than in 2.5.0, its forward error checks, `lci(factorize=True)` and `decompose_technosphere`, and `FastSupplyArraysMixin` with UMFPACK. Adds `bw2calc.utils.lu_solver`. Thanks @simonvanlierde
* `bw_graph_tools` is now an optional dependency, as it depends on `bw2calc`. It is only needed for `PartitionedMonteCarloLCA`; install it with `pip install bw2calc[partitioned]`

## 3.0.0 (2026-10-14)

* [#158](https://github.com/brightway-lca/brightway2-calc/issues/158): Each LCA object now uses its own pypardiso solver instead of the single module-level solver shared by the whole process. Starting a Monte Carlo iteration, or any other reset of an object's solver state, no longer discards the factorization of every other LCA object, and objects which never solve directly, like `JacobiGMRESLCA`, no longer reset anything. **Behavior change**: each object keeps its own factorization in memory until it is garbage collected or reset, so holding many solved LCA objects at once uses more memory. To reuse a factorization, reuse the same LCA object
* [#158](https://github.com/brightway-lca/brightway2-calc/issues/158): Only release an LCA object's Pardiso factorization if it has solved something since the last reset, so `JacobiGMRESLCA` Monte Carlo iterations don't release it again every time after one fallback to the direct solver
* Fix `LCA.score` returning stale normalized or weighted results after `lcia(demand=...)`, `redo_lcia()`, Monte Carlo `next()`, or `normalize()` after `weight()`
* [#172](https://github.com/brightway-lca/brightway2-calc/issues/172): Don't crash when calling `next()` before the matrices are loaded with PARDISO installed. `FastScoresOnlyMultiLCA` now loads the data in this case, as it already did without PARDISO
* [#162](https://github.com/brightway-lca/brightway2-calc/issues/162): Add an adjoint (transposed) solve to `FastScoresOnlyMultiLCA`. It solves `A^T Y = B^T C` once per impact category instead of once per demand, and also returns `product_scores`, the score of one unit of every product. A new `direction` argument (`"auto"`, `"forward"`, or `"adjoint"`) picks the method; `"auto"` uses adjoint when there are more demands than impact categories. The default is `"forward"` for now and will change to `"auto"` in a future release; a `FutureWarning` is raised when that would change the direction of a calculation. Note that `supply_array` isn't calculated in adjoint mode. `product_scores` is always labelled with integer product ids. Adjoint solves are checked with a relative residual and raise `InaccurateSolution` above `residual_tolerance`. Monte Carlo isn't supported in adjoint mode yet. Thanks @lbougan and João Gonçalves
* `FastScoresOnlyMultiLCA` now builds a sparse `demand_matrix` instead of a dense array per demand; `demand_arrays` is still available but built on request, and `FastSupplyArraysMixin.calculate_supply_arrays` also accepts a sparse `[demands, products]` matrix, made dense one chunk at a time.
* [#170](https://github.com/brightway-lca/brightway2-calc/issues/170): `ReversibleRemappableDictionary.remap()` now raises if the dictionary was already remapped; call `unmap()` first. Remapping twice overwrote `original`, so the starting keys were lost
* [#164](https://github.com/brightway-lca/brightway2-calc/issues/164): Fix `FastScoresOnlyMultiLCA` Monte Carlo iterations reusing the characterized biosphere rows from the first iteration, which ignored uncertainty in the biosphere, characterization, normalization, and weighting matrices
* [#168](https://github.com/brightway-lca/brightway2-calc/pull/168): `LCA.to_dataframe(cutoff_mode="fraction")` now compares against the sum of the absolute values in the matrix instead of the signed total. Before, a negative total, or positive and negative values that nearly cancel, let every row pass the cutoff. Thanks @simonvanlierde
* [#168](https://github.com/brightway-lca/brightway2-calc/pull/168): Fix `weight()` (and `normalize()` on `MultiLCA`) reloading its data on every call, which reset the Monte Carlo draw of the weighting or normalization matrix. **Behavior change**: the data is now loaded on the first call only, so changes to `packages`, `selective_use` or `use_distributions` made afterwards are no longer picked up by `weight()` or `normalize()`. Use `LCA.switch_weighting` or `LCA.switch_normalization`, or create a new `MultiLCA`, to load different data
* [#168](https://github.com/brightway-lca/brightway2-calc/pull/168): Fix `MultiLCA.normalize()` after `weight()` leaving `weighted_inventories` calculated from the characterized instead of the normalized inventories
* [#168](https://github.com/brightway-lca/brightway2-calc/pull/168): `switch_method`, `switch_normalization` and `switch_weighting` now require their argument instead of defaulting to a type object
* [#161](https://github.com/brightway-lca/brightway2-calc/pull/161): Merge `JacobiGMRESLCA` into `IterativeLCA`: `IterativeLCA` is now the general iterative solver class (configurable solver, `rtol`, `atol`, `maxiter`, warm starts, preconditioner hook, Monte Carlo safe matrix handling), and `JacobiGMRESLCA` is a subclass which uses GMRES with a Jacobi preconditioner.
* `IterativeLCA` now uses BiCGSTAB with a Jacobi preconditioner by default instead of CGS. As before, `iter_solver=None` (or `False`) solves directly instead; `fallback_solver=None` turns off only the fallback stage.
* `IterativeLCA` keeps the factorization from its first direct solve as a reference factorization. While the technosphere matrix is unchanged, e.g. for a new demand, it solves directly with it, as fast as `LCA`.
* `IterativeLCA` checks every iterative solution by estimating its forward error with the reference factorization (`max_error`, default 1e-6). A residual check alone accepted solutions 20% off for ill-conditioned demands with strong waste or recycling loops, and rejected correct solutions for some construction demands. Solutions which pass this check are accepted even if the solver didn't report convergence, or ran into the time limit.
* If the iterative solver fails, `IterativeLCA` first tries `fallback_solver` (BiCGSTAB) preconditioned with the reference factorization, and only then the direct solver. Each iterative stage has a time limit (`time_limit`, by default the time of the first direct solve), and is skipped for `retry_after` solves after `max_consecutive_failures` failures in a row. `solver_stats` counts the solves done by each stage. After a direct fallback, the factorization it left in the object's pypardiso solver is released right away, so only the reference factorization stays in memory (about 100 MB less for ecoinvent).
* `JacobiGMRESLCA` accepts `iter_solver`; the GMRES-only `restart` and `callback_type` are only passed to solvers which take them.
* `JacobiGMRESLCA` keeps `direct_first_solve=False` by default, so it has no reference factorization and checks solutions only by their residual, which can accept wrong solutions for ill-conditioned systems. Pass `direct_first_solve=True` for the forward error check and the fallback stage.
* `IterativeLCA` limits OpenBLAS to one thread during iterative solves. With pypardiso and no thread limit, OpenBLAS threads competed with Pardiso's MKL threads and made BiCGSTAB 5-10x slower. Adds a dependency on `threadpoolctl`.
* Fix `IterativeLCA` failing on its second solve with SciPy >= 1.14, which removed `atol="legacy"`.
* `IterativeLCA` now updates its initial guess after every solve, not just after the first direct solve.
* Fix `IterativeLCA` and `JacobiGMRESLCA` silently solving the previous technosphere matrix when `technosphere_matrix` was replaced or edited in place between solves without `__next__` or `load_lci_data`, including in the direct fallback after `lci(factorize=True)`.
* `IterativeLCA` no longer retries a solver with `tol` after any `TypeError`, which hid errors raised inside the solver; it now picks `rtol` or `tol` from the solver's signature.
* Fix `JacobiGMRESLCA` Monte Carlo iterations to solve against the current sampled technosphere matrix and fall back to the direct solver if GMRES doesn't converge.
* [#157](https://github.com/brightway-lca/brightway2-calc/issues/157): Don't raise when resetting Pardiso state for a calculation which never used Pardiso, such as `JacobiGMRESLCA`. Thanks @KarinTreyer

## 2.5.0 (2026-05-16)

* [#148](https://github.com/brightway-lca/brightway2-calc/pull/148): Add `PartitionedMonteCarloLCA`, a Monte Carlo LCA class that pre-solves a static background system once and only resamples the stochastic foreground on each iteration
* [#150](https://github.com/brightway-lca/brightway2-calc/pull/150): Fix file handle leak in `switch_method`, `switch_normalization`, and `switch_weighting` — empty `FilteredDatapackage` objects were accumulating in `self.packages`, keeping old method filesystems (e.g. open zip files) alive across repeated calls

### 2.4.0 (2026-02-27)

* [#145](https://github.com/brightway-lca/brightway2-calc/pull/145): Add a `JacobiGMRESLCA` class to solve large technosphere matrices. Thanks @romainsacchi

### 2.3.2 (2026-01-25)

* Update `MethodConfig` for changes in 2.3.1

### 2.3.1 (2026-01-25)

* Handle `str` and `list[str]` impact category identifiers

## 2.3 (2025-12-05)

* Factored out `FastSupplyArraysMixin` to allow for its use in normal `LCA` classes
* Move to a `src` layout
* Move to absolute imports
* [#141](https://github.com/brightway-lca/brightway2-calc/pull/141): Clarify error message of `LCA.check_demand` method related to `Activity` id

### 2.2.2 (2025-11-11)

* Change import detection of `bw2data` to avoid timing bug

### 2.2.1 (2025-10-27)

* Handle version checks for `bw2data.__version__` being a string or a tuple
* Add `FastScoresOnlyMultiLCA` to `bw2calc` namespace

## 2.2 (2025-10-17)

* [#135](https://github.com/brightway-lca/brightway2-calc/pull/135): Fast scores-only multiLCA

### 2.1.1 (2025-09-16)

* [#132](https://github.com/brightway-lca/brightway2-calc/issues/132): `UMFPACK` converts to `CSC` sparse array on factorization and then raises an error
* [#128](https://github.com/brightway-lca/brightway2-calc/pull/128): Recent `fsspec` emitting log messages and breaking tests
* [#120](https://github.com/brightway-lca/brightway2-calc/pull/120): Improve `scikit-umfpack` import error handling

## 2.1 (2025-06-23)

* [#125](https://github.com/brightway-lca/brightway2-calc/pull/125): Remove Numpy version pin to `<2`. Thanks @michaelweinold!

### 2.0.2 (2025-03-21)

* Fix [#110](https://github.com/brightway-lca/brightway2-calc/issues/119): Method `invert_technosphere_matrix` crashes with multi LCA

### 2.0.1 (2024-12-10)

* Update `matrix_utils` dependency

# 2.0 (2024-11-27)

* Add `CachingLCA` class which saves supply vector calculations

## 2.0.DEV23 (2024-09-18)

* Allow `MethodConfig` as an input to `MultiLCA`

## 2.0.DEV22 (2024-09-18)

* Add `MethodConfig` to `__init__.py` for better UX

## 2.0.DEV21 (2024-09-13)

* Fix [#108](https://github.com/brightway-lca/brightway2-calc/issues/108): `MultiLCA` normalizes and weights in all combinations

## 2.0.DEV20 (2024-09-02)

* Bump dependencies as upstream has breaking changes

## 2.0.DEV19 (2024-09-02)

* Fix [#105](https://github.com/brightway-lca/brightway2-calc/issues/105): `MultiLCA` class returning identical results under iteration

## 2.0.DEV18 (2024-07-24)

* [#101](https://github.com/brightway-lca/brightway2-calc/pull/101): Convert `technosphere_matrix` to `csr` when using `pypardiso` for speed boost on repeated calculations.
* [#104](https://github.com/brightway-lca/brightway2-calc/pull/104): Explicitly set array-size in MultiLCA's `lci_calculation()`. Solves bug with a single functional unit passed to `MultiLCA`.

## 2.0.DEV17 (2024-06-05)

### New `MultiLCA` implementation

The new `MultiLCA` implementation support efficient calculation of multiple functional units, impact categories, normalizations, and weightings, and supports advanced features of `bw_processign` datapackages across the complete calculation chain, including scenarios and correlated uncertainty. It also adds usability improvements compared to previous implementations.

To perform a `MultiLCA`, you first need to define your configuration. There is a `pydantic` [validator `MethodConfig`](https://github.com/brightway-lca/brightway2-calc/blob/9c94ec64c68103d21f4c7d262c3038e83fb09978/bw2calc/method_config.py#L8) to make sure it is constructed correctly; see its docs for more info.

Here is an example `MultiLCA` calculation in action:

```python
import bw2data as bd
import bw2io as bi

# All the LCI and LCIA data exist in the current project
functional_units = {
    "γ": {bd.get_node(name="foo").id: 1},
    "ε": {bd.get_node(name="bar").id: 2},
    "ζ": {bd.get_node(name="baz").id: 3},
}
config = {
    "impact_categories": [
        ("first", "categ."),
        ("second", "categ."),
    ],
    "normalizations": {
        ("am I normal?",): [
            ("first", "categ."),
            ("second", "categ."),
        ]
    },
    "weightings": {("heavy", "weight"): [("am I normal?",)]},
}
data_objs = bd.get_multilca_data_objs(functional_units=functional_units, method_config=config)
mlca = MultiLCA(demands=functional_units, method_config=config, data_objs=data_objs)
mlca.lci()
mlca.lcia()
mlca.normalize()
mlca.weight()
mlca.scores
>>> {
  (("heavy", "weight"), ("am I normal?",), ('first', 'categ.'), 'γ'): 190.31896453011996,
  (("heavy", "weight"), ("am I normal?",), ('first', 'categ.'), 'ε'): 42.504568745060126,
  (("heavy", "weight"), ("am I normal?",), ('first', 'categ.'), 'ζ'): 431.9104810103497,
  (("heavy", "weight"), ("am I normal?",), ('second', 'categ.'), 'γ'): 1205.2506281852936,
  (("heavy", "weight"), ("am I normal?",), ('second', 'categ.'), 'ε'): 269.17264029471556,
  (("heavy", "weight"), ("am I normal?",), ('second', 'categ.'), 'ζ'): 5614.00396766416
}
```

One big change compared to previous implementations is the labelling of matrices and results, which is used across the `MultiLCA` class.

The `MultiLCA` class can be used for both static and Monte Carlo calculations. You can configure which types of uncertainty to use where with `selective_use`. See the [`MultiLCA` class docs](https://github.com/brightway-lca/brightway2-calc/blob/main/bw2calc/multi_lca.py) for more information.

Here is an example of a selective use config. In this case, assuming `use_distributions=False` was passed to the `MultiLCA` constructor, on the characterization and weighting matrices would draw from the probability distribution information provided.

```python
{
    "characterization_matrix": {"use_distributions": True},
    "weighting_matrix": {"use_distributions": True},
}
```

**Gotcha**: In `MultiLCA`, you need to use the selective use flags `characterization_matrix`, `normalization_matrix`, and `weighting_matrix`, even though all three of these are dictionaries, and called `characterization_matrices`, `normalization_matrices`, and `weighting_matrices`. This is because selective use flags can also be used in the base `LCA` class, and use the same code. The flags apply to **all** impact categories, normalizations, and weightings; You would need to write a custom subclass to turn on certain forms of uncertainty only for selected impact categories.

Result matrices (`characterized_inventories`, `normalized_inventories`, `weighted_inventories`) are all dictionaries, with each combination of functional unit and impact category/normalization/weighting possible as described in the `MethodConfig`. The values in this dictionary are sparse matrices with the same dimensions as the `inventory`, namely biosphere flows (rows) by processes (columns).

### Other changes

* Removed graph traversal completely - use [bw_graph_tools](https://github.com/brightway-lca/bw_graph_tools) instead.
* Migrate from `fs` to `fsspec`
* Start using [`@` for matrix multiplication](https://peps.python.org/pep-0465/)
* Removed `MonteCarloLCA` (normal LCA class can do Monte Carlo) and added `IterativeLCA` (different solving strategy)
* Fix miscellaneous deprecated API calls

## 2.0.DEV16 (2023-10-22)

* Fix [#78](https://github.com/brightway-lca/brightway2-calc/issues/78): Allow for selective use of distributions or arrays depending on matrix label
* Fix [#77](https://github.com/brightway-lca/brightway2-calc/issues/77): Prevent multiple `remap_inventory_dicts` calls
* Fix [#71](https://github.com/brightway-lca/brightway2-calc/issues/71): Poor error message when no LCIA data is supplied
* Documentation improvements
* Switch packaging to `pyproject.toml`

## 2.0.DEV15 (2023-10-22)

Never happened, can't prove anything :)

## 2.0.DEV14 (2023-08-24)

* Packaging updates

## 2.0.DEV13 (2023-05-07)

* CI workflow updates
* Merge [#65](https://github.com/brightway-lca/brightway2-calc/pull/65): Add PyPI and conda-forge badge
* Fix hidden dependency on `bw2data`

## 2.0.DEV12 (2022-09-19)

* Add some backwards compatiblity methods

## 2.0.DEV11 (2022-08-31)

* Merged [PR #63 Multifunctional graph traversal](https://github.com/brightway-lca/brightway2-calc/pull/63)
* Changed `GraphTraversal` to `AssumedDiagonalGraphTraversal`. `GraphTraversal` still exists as a proxy but raises a `DeprecationWarning`

## 2.0.DEV10 (2022-08-19)

* Add ``LCA.to_dataframe``, based on work by Ben Portner

## 2.0.DEV9 (2022-07-07)

* [#61 wrap_functional_unit missing from multi_lca.py](https://github.com/brightway-lca/brightway2-calc/pull/58)
* MultiLCA is useable again

## 2.0.DEV8 (2022-06-28)

* [#58 use logger at module level, not from LCA](https://github.com/brightway-lca/brightway2-calc/pull/58)
* [#59 Fix a number of testing issues](https://github.com/brightway-lca/brightway2-calc/pull/59)

## 2.0.DEV7 (2022-05-22)

* Add `LCA.keep_first_iteration` to make iteration simpler

## 2.0.DEV6 (2022-04-23)

* Add an optional warning on LCA instantiation if excluding resources (arrays or distributions) which could be useful
* Add function stubs to be used by subclasses on iteration

## 2.0.DEV5 (2021-11-26)

* Fix a bug in `switch_method` if given a `bw2data` method tuuple instead of a list of datapackages.

## 2.0.DEV4 (2021-11-03)

* Add `invert_technosphere_matrix` with algo from @haasad
* Fix `switch_method`, `switch_normalization`, `switch_weighting`

Compatibility changes:

* `LCA.score` will return weighted or normalized score, if weighting or normalization has been performed
* `LCA.weighting` will now trigger a deprecation warning. Switch to `.weight` instead.
* `LCA.redo_lci` deprecated in favor of `LCA.lci(demand)`; `LCA.redo_lcia` deprecated in favor of `LCA.lcia(demand)`

## 2.0.DEV3 (2021-10-17)

* Fix for constructing characterization matrices with semi-regionalized impact categories

## 2.0.DEV2 (2021-10-01)

* More 2.5 work and fixes

# 2.0.DEV1

Version 2.0 brings a number of large changes, while maintaining backwards compatibility (except for dropping Py2). The net result of these changes is to prepare for a future where data management is separated from calculations, and where working with large, complicated models is much easier.

## Future DEV releases

Before 2.0 is released, the following features will be added:

* Presamples will be adapted to use `bw_processing`
* Logging will be taken seriously :)
* ~~LCA results to dataframes~~

## Breaking changes

### Simplification of user endpoints

The structure of this library has been simplified, as the `LCA` class can now perform static, stochastic (Monte Carlo), iterative (scenario-based), and single-matrix LCA calculations. Matrix building has been moved to the [matrix_utils](https://github.com/brightway-lca/matrix_utils) library.

### Python 2 compatibility removed

Removing the Python 2 compatibility layer allows for much cleaner and more compact code, and the use of some components from the in-development Brightway version 3 libraries. Compatible with `bw2data` version 4.0.

### Removal of classes and methods

* `LCA.rebuild_*_matrix` methods are removed. See the [TODO]() notebook for alternatives.
* `DirectSolvingMixin` and `DirectSolvingMonteCarloLCA` are removed, direct solving is now the default
* `ComparativeMonteCarlo` is removed, use `MultiLCA(use_distributions=True)` instead
* `SingleMatrixLCA` is remove, use `LCA` instead. It allows for empty biosphere matrices.

### Simplified handling of mapping dictionaries

Mapping dictionaries map the database identifiers to row and column indices. In 2.5, these mapping dictionaries are only created on demand; avoiding their creation saves a bit of time and memory.

Added a new class (`DictionaryManager`) and made it simpler reverse, remap, and get the original dictionaries inside an `LCA`. Here is an example:

```python
LCA.dicts.biosphere[x]
>> y
LCA.dicts.biosphere.original # if remapped with activity keys
LCA.dicts.biosphere.reversed[y]  # (generated on demand)
>> x
```

The dictionaries in a conventional LCA are:

* LCA.dicts.product
* LCA.dicts.activity
* LCA.dicts.biosphere

~~`LCA.reverse_dict` is removed; all reversed dictionaries are available at `LCA.dicts.{name}.reversed`~~.

In 2.5, these mapping dictionaries are not automatically "remapped" to the `(database name, activity code)` keys. You will need to call `.remap_inventory_dicts()` after doing an inventory calculation to get mapping dictionaries in this format.

### Weighting is a diagonal matrix instead of a single number

It is easier to have everything in the same mode of operation. This also allows for the use of arrays, distributions, interfaces, etc. in weighting. Implemented in new `SingleValueDiagonalMatrix` class.

## Architectual changes

### Use of `bw_processing`

We now use [bw_processing](https://github.com/brightway-lca/bw_processing) to load processed arrays. `bw_processing` has separate files for the technosphere and biosphere arrays, and explicit indication of . Therefore, the `TechnosphereBiosphereMatrixBuilder` is no longer necessary, and is removed.

### No dependency on `bw2data`

`bw2data` is now an optional install, and even if available only a single utility function is used to prepare input data. `bw2calc` is primarily intended to be used as an independent library.

### Changes in Monte Carlo


## Smaller changes

### New LCA input specification

The existing input specification is still there, but this release also adds the ability to specify input arguments compatible with Brightway version 3. Previously, we would write `LCA({some demand}, method=foo)` - this requires `bw2calc` to use `bw2data` to figure out the dependent databases of the functional unit in `some demand`, and then to get the file paths of all the necessary files for both the inventory and impact assessment. The new syntax is `LCA({some demand}, data_objs)`, where `some demand` is already integer IDs, and `data_objects` is a lists of data packages (either in memory or on the filesystem).

`bw2data` has a helper function to prepare arguments in the new syntax: `prepare_lca_inputs`.

This new input syntax, with consistent column labels for all structured arrays, removes the need for `IndependentLCAMixin`. This is deleted, and the methods `get_vector`, `get_vector_metadata`, and `set_vector` are added.

### More robust matrix building

More tests were identified, and undefined behaviour is now specified. For example, the previous matrix builders assumed that the values in the provided row or column dictionaries were sequential integers starting from zero - this assumption is now relaxed, and we allow this dictionary values to start with an offset. There are also tests and documentation on what happens under various cases when `drop_missing` is `False`, but missing values are present.

### 1.8.0 (2020-02-27)

* Replace `.todense` with `.toarray` to satisfy changes in Scipy API
* Add `atol` parameter to iterative solver to satisfy changes in Scipy API
* Fix regression in 1.7.7 which raises errors when no new `demand` was present ([PR #6](https://bitbucket.org/cmutel/brightway2-calc/pull-requests/6))

### 1.7.8 (2019-11-01)

* Add check to make sure not all arrays are empty during matrix construction
* Allow numpy loading pickled data

### 1.7.7 (2019-10-31)

Switch `lca.demand` when running `.redo_lci` or `.redo_lcia`. Thanks Aleksandra Kim!

### 1.7.6 (2019-10-22)

Fixed [#25](https://bitbucket.org/cmutel/brightway2-calc/issues/25/function-load_arrays-in-utilspy-unsorted): Sort array filepaths when loading. Thanks Pedro Anchieta!

### 1.7.5 (2019-09-19)

Merged [Pull Request #4](https://bitbucket.org/cmutel/brightway2-calc/pull-requests/4/numpy-array-passthrough/diff) to directly pass Numpy or byte arrays instead of filepaths. Thanks Jan Machacek!

### 1.7.4 (2019-08-23)

* Improved support for independent LCA calculations (i.e. without Brightway2 databases, only processed arrays)
* Added ability to calculate LCAs in a single matrix (for BONSAI)

### 1.7.3 (2018-10-24)

Updated Monte Carlo for upstream presamples changes

### 1.7.2 (2018-08-21)

Merged [Pull Request #3](https://bitbucket.org/cmutel/brightway2-calc/pull-requests/3/correcting-flow-and-impact-calculations/diff) to fix some attributes in graph traversals. Thanks Bernhard Steubing!

### 1.7.1 (2018-02-14)

Compatibility with `presamples` release version

## 1.7 (2018-01-18)

Add compatibility with `bw_presamples`

### 1.6.4 (2018-01-12)

Really fix bug in seed generation for pooled Monte Carlo calculations

### 1.6.3 (2018-01-11)

* [JOSS submission](https://joss.theoj.org/papers/6c24869ed7f1e66b3b837c31579c6fe5)
* Fix bug in MultiMonteCarlo
* Add some logging to support presamples in the future

### 1.6.2 (2017-04-17)

Fix license text

### 1.6.1 (2017-04-06)

Simplify indexing

## 1.6 (2017-04-05)

Replace `bw2speedups` indexing with numpy array trickiness which is ~5 times faster

### 1.5.4 (2017-02-24)

Remove non-ascii characters from license text, because [setuptools](ttps://github.com/pypa/setuptools/issues/984)

### 1.5.3 (2016-10-28)

* Restructure imports to not depend on `bw2data`
* Use `io.open` in `setup.py`

### 1.5.2 (2016-10-28)

Specify encoding of license file

### 1.5.1 (2016-09-15)

Bugfix for broken import statement

## 1.5 (2016-09-15)

Merge pull request from Adrian Haas to enable Pardiso solver usage when available.

## 1.4 (2016-07-14)

* Added utility functions for `load_calculation_package` and `save_calculation_package` for independent LCAs and cloud computing.
* Compatibility with `bw2data` 2.3

### 1.3.6 (2016-07-01)

Fixed bugs where RNG and technosphere matrix builder would change values in arrays meant to be static

### 1.3.5 (2016-07-01)

Fix bugs and add tests for `ParameterVectorLCA`

### 1.3.4 (2016-06-10)

Changed `ParameterVectorLCA`: Can no longer be called, split off `rebuild_all` into a separate method, added tests.

### 1.3.3 (2016-06-10)

Better test coverage and Windows comaptibility

### 1.3.2 (2016-06-08)

* FEATURE: Add class and mixin for Monte Carlo using direct solvers
* CHANGE: Move tests to root directory and add Monte Carlo tests
* CHANGE: Consistent use of `__next__` and `next()` so that all Monte Carlo iterator classes are Py2/3 compatible and programmed the same way. `ParameterVectorLCA.next()` will no longer work on Python 3; instead, call `next(ParameterVectorLCA)`. When providing a new vector, call the class itself (after it is instantiated): `pv = ParameterVectorLCA(args); pv(new_vector)`.

### 1.3.1 (2016-06-06)

* CHANGE:Updates for bw2data 2.2
* BUGFIX: Correctly handle regionalized CFs in site-generic calculations
* FEATURE: Add contribution methods to LCA classes

## 1.3 (2016-05-28)

BUGFIX: Correctly handle project names in multiprocess calculations

### 1.2.1 (2016-03-14)

BUGFIX: `switch_*` was seriously broken due to new handling of processed arrays filepaths

## 1.2 (2016-03-14)

* Feature: Py3 compatibility
* FEATURE: Independent LCAs which don't rely on bw2data and the brightway2 ecosystem
* Feature: Add `DenseLCA`
* FEATURE: Added `switch_*` and `to_dataframe` methods to LCA class
* FEATURE: Allow graph traversal to skip links in static databases
* BUGFIX: Terminate multiprocessing pools after calculations
* CHANGE: Load data automatically in Monte Carlo
* CHANGE: Automatically clean dirty databases before starting calculations

Plus lots of small bugfixes, and compatibility with `projects`.

# 1.0 (2015-03-08)

CHANGE: Split activities and products

### 0.17.1 (2015-02-13)

BUGFIX: Don't require substitution in `TYPE_DICTIONARY`.

## 0.17 (2015-02-13)

* FEATURE: Properly handle `substitution` type exchanges
* CHANGE: Compatible with bw2data version 2
* BUGFIX: Fix handling of nested dependent databases

### 0.16.1 (2014-12-05)

* CHANGE: Better documentation for most code.
* BUGFIX: Graph traversal handles most coproducts, and raises sensible errors when it can't.

## 0.16 (2014-08-03)

FEATURE: Changes in MatrixBuilder should make normal static LCA calculations about three times faster.

### 0.15.1 (2014-07-30)

Update dependencies.

## 0.15 (2014-06-11)

BREAKING CHANGE: Use `Database.filename` for processed data. Requires update to bw2data version 0.16 or greater.

## 0.13 (2014-04-16)

* BREAKING CHANGE: LCA.fix_dictionaries now sets/uses `_mapped_dict` to determine if `fix_dictionaries` has been called.
* BUGFIX: LCA.build_demand_array doesn't break if `fix_dictionaries` has been called.

## 0.12 (2014-02-13)

BREAKING CHANGE: Matrix builder will only include parameter array rows that are correctly mapped, instead of raising an error when unmapped rows occur. This behaviour can be turned off by passing `drop_missing=False`.

### 0.11.1 (2014-01-29)

BUGFIX: Change column names in method matrix building to be consistent with `bw2data` 0.11

## 0.11 (2014-01-26)

* BREAKING CHANGE: Graph traversal was reworked, and some functionality for interpreting the output was moved to `bw2analyzer`.
* BREAKING CHANGE: Deleted `SimpleRegionalizedLCA` class. Regionalization will be provided in bw2regional.
* BREAKING CHANGE: Deleted initial sensitivity work, moved for now to branch, as it was not yet usable.
* FEATURE: Much better and more thorough documentation.
* FEATURE: Improved testing and test coverage
