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

## Repeated local TKET batches

With the Quantinuum extra installed, set `OMP_NUM_THREADS=1` and run
`python -m benchmarks.tket_binding`. The benchmark measures backend creation,
compilation and complete batch latency for four parameter sets. It checks counts
or state vectors against an uncached run on each of the three local simulators.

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

## H-DES statevectors with Aer

The Euler workload reproduces the quantum part of the H-DES
`developer_handoff/scripts/profile_cmaes_cost.py` benchmark. Each candidate
evaluates two exact statevectors from one Rx–CZ cascade layer, with the same
13 seeded parameter vectors and field scales. The classical grid, projection,
and cost computation are outside the timed region. A 256-candidate run cycles
through the same vectors to exercise the submission cap and result retention.

For the H-DES reference Jacobian cases, `--hdes-psr md` and `--hdes-psr cfd`
evaluate the parameter-shift circuits for one field at its configured initial
angles. Add the H-DES checkout to `PYTHONPATH` to use these options. The
benchmark reuses the existing case builders and shift preparation, including
the removal of inactive shifts. Use `--field F_0` or `--field F_1` to select a
field. The number of points comes from the actual shifts for that field.

Run each configuration sequentially in a fresh process with `psutil` installed.
Set `OMP_NUM_THREADS=4` and `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`,
and `NUMBA_NUM_THREADS=1` before launching Python. For example:

```bash
python -m benchmarks.vqa_aer --euler --qubits 10 --points 13 --batch 128 --threads 4 --experiments 1 --repeat 7
python -m benchmarks.vqa_aer --euler --qubits 12 --points 256 --batch 128 --threads 4 --experiments 4 --repeat 7
python -m benchmarks.vqa_aer --euler --qubits 12 --points 256 --batch 128 --threads 4 --experiments 4 --repeat 7 --max-result-bytes 12582912
python -m benchmarks.vqa_aer --hdes-psr md --field F_0 --batch 128 --threads 4 --experiments 1 --repeat 7
python -m benchmarks.vqa_aer --hdes-psr cfd --field F_0 --batch 128 --threads 4 --experiments 4 --repeat 7
```

Compare `--experiments 1` and `--experiments 4` at the same thread budget.
Use caps of 64, 128, 256 and 512 for the 256-candidate run.
With `--max-result-bytes`, the caller consumes and releases one block at a time.
The benchmark measures the Aer simulation call, including the return from
native code, and MPQP result extraction separately. Total time also includes
binding and counting the result payload.

The reported peak RSS covers the process through the timed repetitions. End
RSS is measured with the returned tuple still alive or after the final streaming
block has been released. Statevector payload counts amplitudes and probabilities
at 24 bytes per basis element. Sample payload counts packed outcomes, integer
counts and probabilities. Add `--all-targets --shots 2048` to measure a wider
sample result. After timing, the statevector benchmark checks every output
against one-candidate evaluations at one Aer thread and prints the actual
experiment and state-update allocations.

With Aer 0.17.2 on Windows and one Aer thread, the runs below compare the
retained API and the byte-budgeted iterator with the same number of executions
per submission. Each timing range spans the medians of two processes with
three repetitions each, with the order reversed between pairs.

| Workload | Results | Payload (MiB) | Peak RSS (MiB) | Total (ms) | Aer simulation (ms) | MPQP extraction (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Euler, 14 qubits, 96 rows, 32 executions per submission | Retained | 72 | 380–381 | 686–693 | 150–169 | 39–45 |
| Euler, 14 qubits, 96 rows, 32 executions per submission | 12 MiB budget | 12 | 319–320 | 699–701 | 169–180 | 36–37 |
| All targets, 9 qubits, 2048 shots, 192 rows, 8 executions per submission | Retained | 0.42 | 308 | 1701–1904 | 1321–1413 | 92–94 |
| All targets, 9 qubits, 2048 shots, 192 rows, 8 executions per submission | 72 KiB budget | 0.04 | 294–296 | 1749–2452 | 1348–1903 | 98–125 |

The sampling times vary across processes. The sample budget uses the maximum
number of distinct outcomes, while the observed payload counts only outcomes
that appeared. Reproduce the comparison with the commands below, using
`--batch 128 --max-result-bytes 12582912` for the Euler iterator and
`--batch 128 --max-result-bytes 73728` for the sampling iterator.

```bash
python -m benchmarks.vqa_aer --euler --qubits 14 --points 96 --threads 1 --batch 32
python -m benchmarks.vqa_aer --qubits 9 --points 192 --all-targets --shots 2048 --threads 1 --batch 8
```

Historical measurements with caller-side splitting by execution count used
MPQP `75f55e37`, H-DES `a933170`, NumPy 2.5.4,
Qiskit 2.3.1 and Aer 0.17.2 on Windows with an Intel i7-1365U. At 13 Euler
candidates, all 26 executions fit under the cap. Two fresh processes per setting
gave medians of 381–675 executions/s with one experiment and 412–456 with four
at 10 qubits, and 336–555 versus 321–350 at 12 qubits. Reversing the run order
changed which allocation was faster.

For 256 Euler candidates, each cell gives median executions/s and peak RSS in MiB.

| Local cap | Parallel experiments | Results | 10 qubits | 12 qubits |
| ---: | ---: | --- | ---: | ---: |
| 64 | 1 | Retained | 527 / 349 | 464 / 391 |
| 64 | 4 | Retained | 425 / 354 | 378 / 396 |
| 64 | 4 | Released per block | 455 / 335 | 368 / 342 |
| 128 | 1 | Retained | 464 / 352 | 359 / 398 |
| 128 | 4 | Retained | 450 / 358 | 392 / 404 |
| 128 | 4 | Released per block | 501 / 341 | 428 / 360 |
| 256 | 1 | Retained | 662 / 360 | 485 / 412 |
| 256 | 4 | Retained | 535 / 367 | 406 / 419 |
| 256 | 4 | Released per block | 505 / 357 | 472 / 389 |
| 512 | 1 | Retained | 446 / 375 | 325 / 438 |
| 512 | 4 | Retained | 616 / 388 | 452 / 442 |

With all results retained, cap 128 lowered peak RSS by 23–41 MiB relative to
one 512-execution submission. Releasing each block at cap 128 and four parallel
experiments lowered peak RSS by a further 17 MiB at 10 qubits and 44 MiB at
12 qubits. The corresponding live state payload fell from 12 to 3 MiB and
from 48 to 12 MiB. Throughput varied across repetitions. These measurements
support keeping the cap of 128 and the existing Aer defaults.

Each reference PSR run for field `F_0` used 72 shifts. The cap of 64 split the
submission into 64 and 8 executions. Caps of 128 and higher fit all 72 into one
submission. Each cell gives median executions/s and peak RSS in MiB.

| Local cap | Parallel experiments | md, 4 qubits | cfd, 6 qubits |
| ---: | ---: | ---: | ---: |
| 64 | 1 | 147 / 363 | 103 / 373 |
| 64 | 4 | 140 / 366 | 103 / 377 |
| 128 | 1 | 210 / 364 | 91 / 373 |
| 128 | 4 | 138 / 368 | 78 / 376 |

The live state payload for these PSR runs was below 0.12 MiB. At cap 128,
one experiment had the higher median throughput in both cases.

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

## VQA cost callbacks and peak memory

Run each command in a fresh process with `OMP_NUM_THREADS=2` and
`OPENBLAS_NUM_THREADS=2`. Repeat with `--cost block`, and repeat the first
workload with `--points 32` to measure a single block.

```bash
python -m benchmarks.vqa_aer --euler --qubits 13 --points 512 --batch 64 --threads 2 --repeat 1 --cost population
python -m benchmarks.vqa_aer --qubits 10 --all-targets --shots 512 --points 512 --batch 64 --threads 2 --repeat 1 --cost population
```

Peak RSS in MiB over two processes per setting on Windows with Python 3.13.18,
Qiskit 2.3.1 and Aer 0.17.2:

| Workload | Candidates | Rows per block at most | Population callback | Block callback |
| --- | ---: | ---: | ---: | ---: |
| Euler, two 13-qubit statevectors per row | 32 | 32 | 319 | 320 |
| Euler, two 13-qubit statevectors per row | 512 | 32 | 530–531 | 326 |
| Sampling, one 10-qubit circuit per row | 512 | 64 | 330–332 | 307–309 |

Both callbacks produced the same number of costs and the same checksum of the
ordered costs for each workload. The absolute peaks include Aer, imports and
the retained costs.

To compare the circuit-count limit with a numeric result budget, run each
command in a fresh process, then repeat without `--max-result-bytes`.

```bash
python -m benchmarks.vqa_aer --euler --qubits 15 --points 48 --threads 1 --repeat 1 --cost block --max-result-bytes 9437184
python -m benchmarks.vqa_aer --qubits 11 --all-targets --shots 1024 --points 48 --threads 1 --repeat 1 --cost block --max-result-bytes 139264
```

The budgets fit six pairs of exact statevectors and seven sampled candidates
per block, respectively. Changing Aer batch sizes can change the counts
observed at a fixed seed. The controlled-counts test in
`tests/execution/test_vqa.py` checks cost equality with fixed observations.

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

### Runtime Estimator reuse with shots

Run the warmed public `mpqp.run` path on noiseless Aer with fixed simulator
seed and one simulation thread. The benchmark compares a new Runtime Estimator
per call with one retained for the given workload. Both paths still prepare
the MPQP job and read its result. Nine paired repetitions alternate the order
of the two configurations and time 30 calls per configuration and repetition.
The warm-up checks equality of the sampled expectation values.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 QISKIT_PARALLEL=FALSE \
  python -m benchmarks.ibm_estimator_aer
```

On Windows with an Intel i7-1365U, Qiskit 2.3.1, Aer 0.17.2 and IBM Runtime
0.43.1, the median timings were:

| Workload | Construction | Share of fresh run | Fresh run | Reused run | Paired gain (range) |
| --- | ---: | ---: | ---: | ---: | ---: |
| One `Ry(0.3)`, Z, 64 shots | 402 µs | 3.90% | 10.30 ms | 10.49 ms | −1.86% (−11.27% to +21.34%) |
| Six qubits, 16 parameter points, three Pauli observables, 512 shots | 250 µs | 0.26% | 96.39 ms | 110.74 ms | −8.76% (−50.81% to +24.31%) |

The paired gain is the median of `(fresh − reused) / fresh` across repeats.
The timing spread spans both gains and losses. IBM Runtime 0.43.1 also creates
the underlying Qiskit `BackendEstimatorV2` on each local submission, even with
a retained Runtime Estimator. The sampled MPQP path continues to construct its
Runtime Estimator per call given the small construction share and the absence
of a consistent end-to-end gain.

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
