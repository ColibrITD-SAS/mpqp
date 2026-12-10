# MPQP performance benchmarks

This suite measures the performance of key MPQP operations without making network
requests or running jobs on a quantum provider.

The current benchmarks cover:

- circuit construction;
- circuit depth calculation;
- circuit conversion to a matrix;
- QASM 2 import and export;
- Pauli-string grouping.

All locally generated results are stored in `.benchmarks/`. This directory is
ignored by Git to keep generated files away from the repository root and prevent
them from being committed accidentally.

## Installation

From the root of the MPQP repository:

```bash
python -m pip install -r requirements-dev.txt
```

## Running benchmarks locally

Run the benchmarks and display the results in the terminal:

```bash
python -m pytest benchmarks --benchmark-only
```

Export the results as JSON:

```bash
python -m pytest benchmarks --benchmark-only --benchmark-json=.benchmarks/results/benchmark-results.json
```

Save a baseline:

```bash
python -m pytest benchmarks --benchmark-only --benchmark-save=baseline
```

`pytest-benchmark` saves this baseline in a subdirectory of `.benchmarks/`
corresponding to the operating system and Python version.

Compare a new run against this baseline and fail if the median execution time
increases by more than 15%. Use the numeric prefix printed when saving the
baseline: for example, `0001` for `0001_baseline.json`.

```bash
python -m pytest benchmarks --benchmark-only --benchmark-compare=0001 --benchmark-compare-fail=median:15%
```

Generate SVG charts from saved measurements:

```bash
pytest-benchmark compare --histogram=.benchmarks/reports/benchmark-histogram
```

The standard `python -m pytest` command continues to run only the functional tests
in `tests/`.

## Local VQA sampling with Aer

Run each configuration in a fresh process. The benchmark reports median sampling
throughput (including MPQP result construction) and peak process resident memory
(including imports and the retained results). Windows requires `psutil`.

```bash
python -m benchmarks.vqa_aer --points 2048 --batch 128
python -m benchmarks.vqa_aer --points 128 --qubits 18 --layers 8 --batch 128 --threads 4 --experiments 1
python -m benchmarks.vqa_aer --points 128 --qubits 18 --layers 8 --batch 128 --threads 4 --experiments 4
```

Keep a fixed Aer thread budget when comparing parallel experiments with parallel
state updates. The benchmark sets `max_parallel_shots=1` and uses one MPQP caller.
When running concurrent callers, share the CPU budget across them and account for
any BLAS threads. Aer experiment and shot parallelism are mutually exclusive.
See the [AerSimulator options](https://qiskit.github.io/qiskit-aer/stubs/qiskit_aer.AerSimulator.html).

Reference measurements on Windows with Aer 0.17.2 and an Intel i7-1365U used
four Aer threads and one BLAS thread. With 2,048 points on a four-qubit circuit,
the local cap of 128 reduced peak resident memory by 61–82 MiB across two
comparisons with a single batch. Throughput fell by 18–27% in those comparisons.

| Local cap | Peak resident memory (MiB) | Executions/s |
| ---: | ---: | ---: |
| 32 | 342 | 873 |
| 128 | 346–348 | 762–926 |
| 256 | 350 | 890 |
| 2,048 | 407–430 | 926–1,261 |

At 18 qubits with a cap of 128, one experiment using four threads reached
105 executions/s and 360 MiB. Four parallel experiments using one thread each
reached 128 executions/s and 362 MiB. Repeat the comparison on the target workload
before changing Aer defaults. The benchmark samples one qubit, keeping the
measurement basis small as circuit width increases.

The VQA execution cap applies locally. Remote submissions group executions by
job type and shot count and are subject to provider-specific submission limits.
See [IBM Quantum job limits](https://quantum.cloud.ibm.com/docs/en/ibm-quantum-compute/job-limits).

## Full-width computational basis sampling with Aer

Run each size in a fresh process with `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`,
and `MKL_NUM_THREADS` set to `1`.

```bash
python -m benchmarks.sampled_basis_aer --qubits 12
python -m benchmarks.sampled_basis_aer --qubits 14
python -m benchmarks.sampled_basis_aer --qubits 14 --sparse
```

The circuit flips qubit 0 and measures all qubits for 128 shots. The benchmark
checks the deterministic counts and retrieves the result by circuit from a
`BatchResult`. The `--sparse` run reads `Result.sparse_counts` alone. Peak
resident memory includes imports and the first Aer call.

On Windows with Python 3.13 and Aer 0.17.2, the eager baseline at `a1226083` used
1,117 MiB at 12 qubits. Its 14-qubit run was stopped after crossing the 1.5 GiB
measurement limit. With lazy basis vectors, the 12- and 14-qubit runs peaked at
322 and 323 MiB. At 14 qubits, construction and result lookup each took less
than 1 ms, and the first sampling call took 2.28 s.

On the same 14-qubit workload, a Windows run with Python 3.13.18 and Aer
0.17.2 peaked at 327.0 MiB before lazy SAMPLE counts, 324.7 MiB with dense
count access, and 325.7 MiB with sparse count access. The process peaks are
within 2.3 MiB of each other.

## CMA-ES restarts under an evaluation cap

Run with `cma` and the Qiskit provider installed. The Ising objective uses
zero-shot expectations on local Aer.

```bash
python -m benchmarks.vqa_cmaes --budget 4096 --seeds 12
```

The comparison uses four-dimensional sphere and Rastrigin objectives and a
four-qubit ferromagnetic Ising ring. Each seed starts from the same point, step
size and population of eight for all methods. After the initial run, the
restart methods draw new starting points uniformly from `[-pi, pi]^4`.
The current MPQP optimizer is the reference. The other methods use pycma's
batched `fmin2` with fixed population, IPOP or BIPOP and `restarts=9`.
[pycma restart and batch options](https://cma-es.github.io/apidocs-pycma/cma.evolution_strategy.html)

Each method has the same cap on candidate evaluations. An entire population is
submitted in one objective call. If the next population exceeds the remaining
budget, the trial ends with the best candidate already evaluated. The output
reports actual evaluation counts, runs with at least one evaluated population,
median gaps to the known optimum, solved seeds and paired wins, ties and losses
against the reference. The absolute tolerance for solved seeds and ties is
`1e-8`.

On Windows with pycma 4.5.0 and Aer 0.17.2, the command above produced these
results with seeds 1–12:

| Metric | Reference | Fixed population | IPOP | BIPOP |
| --- | ---: | ---: | ---: | ---: |
| Sphere solved | 12/12 | 12/12 | 12/12 | 12/12 |
| Rastrigin median gap | 5.97 | 2.98 | 2.98 | 3.48 |
| Ising solved | 0/12 | 12/12 | 12/12 | 11/12 |

The reference stopped after 800–936 evaluations on Ising. The restart variants
used 4,070–4,096 evaluations. Fixed-population restarts matched or exceeded IPOP
and BIPOP on these aggregate quality metrics.

## Local IBM Estimator construction

Measure construction with a pre-created Aer backend. Use the median of the seven
per-call timings printed in verbose mode. Both commands run locally.

```bash
python -m timeit -v -n 200 -r 7 -s "from qiskit_aer import AerSimulator; from qiskit_aer.primitives import EstimatorV2; backend = AerSimulator(shots=0)" "EstimatorV2(options={'backend_options': backend.options})"
python -m timeit -v -n 200 -r 7 -s "from qiskit_aer import AerSimulator; from qiskit_ibm_runtime import EstimatorV2; backend = AerSimulator(shots=0)" "EstimatorV2(mode=backend, options={'default_shots': 64})"
```

On Windows with an Intel i7-1365U, Qiskit 2.3.1, Aer 0.17.2 and IBM Runtime
0.45.1, median construction took 166 µs for Aer exact and 147 µs for Runtime
with 64 shots. The Runtime submit-and-result latency was about 8 ms for one
`Ry(0.3)` gate measured in Z. For MPQP's exact `run` on that circuit with one
OpenMP thread, median latency was 4.82 ms with reuse and 5.13 ms when replacing
`_get_exact_aer_estimator` with its `__wrapped__` function. The circuit was
warmed up first and both configurations used nine repetitions of 80 calls.

## GitHub Actions workflow

The `.github/workflows/benchmarks.yml` workflow can run:

- automatically after a push or merge to `main`;
- automatically on `perf-benchmark`, also saving the measurement;
- manually from **Actions → Benchmarks dashboard → Run workflow**.

The following inputs are available for manual runs:

| Input             | Description                                                      |
| ----------------- | ---------------------------------------------------------------- |
| `runner`          | Machine used to measure performance.                             |
| `python_version`  | Python version to use.                                           |
| `commit_ref`      | Branch, tag, or SHA to benchmark. Empty uses the current commit. |
| `save`            | Whether to add the result to the permanent history.              |
| `gh_pages_branch` | Target branch in `MPQP-PrivateBenchmark`.                        |

The benchmark suite always comes from the revision that triggers the workflow.
`commit_ref` selects only the MPQP revision to install and measure, so commits
without a `benchmarks/` directory can also be benchmarked. The selected revision
must be installable with the chosen Python version and support the APIs used by
the suite. Benchmarks import the installed package, and the JSON commit metadata
identifies the selected revision.

The workflow first creates its JSON files in a directory identifying the runner
and Python version:

```text
.benchmarks/<system>-CPython-<version>/log/<run>_<commit>.json
```

For example:

```text
.benchmarks/Linux-CPython-3.12/log/42_a1b2c3d4.json
```

The files are available as GitHub Actions artifacts for 90 days. When a measurement
is saved, the same JSON file is also archived alongside the web page in
`MPQP-PrivateBenchmark`.

## How `save` works

With `save=false`, the workflow:

1. runs the benchmarks;
2. produces the JSON file under `.benchmarks/<environment>/log/`;
3. compares the results with the existing history;
4. adds a summary in GitHub Actions;
5. does not push any changes to `MPQP-PrivateBenchmark`.

With `save=true`, it performs the same operations, then adds the measurement and
updates the web page in:

```text
ColibrITD-SAS/MPQP-PrivateBenchmark
```

Automatic runs on `main` and `perf-benchmark` are always saved, even though the
`save` input is not present for push events.

If publishing fails at the `Check benchmark publishing token` step, the secret is
missing. If it fails later during `github-action-benchmark`, check that the token
has not expired, that its organization access is approved, and that it has
**Contents: Read and write** permission on `MPQP-PrivateBenchmark`.

## MPQP-PrivateBenchmark repository layout

Results are separated by operating system and Python version so that comparisons
use measurements from equivalent environments:

```text
MPQP-PrivateBenchmark/
└── dev/
    ├── Linux-CPython-3.12/
    │   ├── index.html
    │   ├── data.js
    │   └── log/
    │       ├── 41_a1b2c3d4.json
    │       └── 42_e5f6a7b8.json
    └── Windows-CPython-3.12/
        ├── index.html
        ├── data.js
        └── log/
            └── 43_c9d0e1f2.json
```

The Linux/Python 3.12 page is available at the following URL when GitHub Pages is
enabled:

```text
https://colibritd-sas.github.io/MPQP-PrivateBenchmark/dev/Linux-CPython-3.12/
```

Each page shows performance over time for each benchmark, along with the
corresponding commit information. Each chart displays the latest 100 measurements.
