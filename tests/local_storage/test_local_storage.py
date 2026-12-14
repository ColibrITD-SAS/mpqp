from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from mpqp import *
from mpqp.local_storage.delete import (
    remove_all_with_job_id,
    remove_jobs_with_id,
    remove_jobs_with_jobs_local_storage,
    remove_results_with_id,
    remove_results_with_job,
    remove_results_with_job_id,
    remove_results_with_result,
    remove_results_with_results_local_storage,
)
from mpqp.local_storage.load import (
    get_all_jobs,
    get_all_results,
    get_jobs_with_id,
    get_jobs_with_job,
    get_jobs_with_result,
    get_results_with_id,
    get_results_with_job_id,
    get_results_with_result,
    get_results_with_result_and_job,
    jobs_local_storage_to_mpqp,
    results_local_storage_to_mpqp,
)
from mpqp.local_storage.queries import (
    fetch_all_jobs,
    fetch_all_results,
    fetch_jobs_with_id,
    fetch_jobs_with_job,
    fetch_jobs_with_result,
    fetch_results_with_id,
    fetch_results_with_job,
    fetch_results_with_job_id,
    fetch_results_with_result,
    fetch_results_with_result_and_job,
)
from mpqp.local_storage.save import insert_jobs, insert_results
from mpqp.local_storage.setup import DictDB, setup_local_storage
from tests._mpqp_files import STORAGE_SEED, isolated_mpqp_files

pytestmark = pytest.mark.skipif(
    "--long-local" not in sys.argv and "--long" not in sys.argv,
    reason="local_storage not tested in short tests",
)


def create_test_local_storage(
    database: Path, providers: list[str] | None = None
) -> None:
    if providers is None:
        providers = ["all"]
    devices = []
    if len(providers) == 0:
        devices = [
            IBMDevice.AER_SIMULATOR
        ]  # AER_SIMULATOR is always available, so we can be sure that the tests will run even if no provider is selected
    else:
        device_map = {
            "cirq": GOOGLEDevice.CIRQ_LOCAL_SIMULATOR,
            "qiskit": IBMDevice.AER_SIMULATOR,
            "braket": AWSDevice.BRAKET_LOCAL_SIMULATOR,
            "myqlm": ATOSDevice.MYQLM_CLINALG,
        }
        for provider in providers:
            if provider == "all":
                devices = list(device_map.values())
                break
            if provider == "azure":
                continue
            if provider in device_map:
                devices.append(device_map[provider])
            else:
                raise ValueError(f"Unknown provider: {provider}")

    with isolated_mpqp_files():
        setup_local_storage(str(database))
        c = QCircuit([H(0), CNOT(0, 1), BasisMeasure()], label="H CX BM")
        result = run(c, device=devices)
        insert_results(result)
        result2 = run(c, device=devices)
        insert_results(result2)

        c = QCircuit([H(0), BasisMeasure()], label="H BM")
        result3 = run(c, device=devices)
        insert_results(result3)

        c1 = QCircuit([], nb_qubits=2)
        c2 = QCircuit([Id(0), Id(1)], nb_qubits=2, label="Id")

        result12 = run([c1, c2], device=devices)
        insert_results(result12)


@pytest.fixture
def mock_local_storage_results() -> list[dict[str, DictDB | Result]]:
    results = fetch_all_results()
    local_storage_results = []
    for result in results:
        local_storage_results.append(
            {
                "result_local_storage": result,
                "result": results_local_storage_to_mpqp(result)[0],
            }
        )

    return local_storage_results


@pytest.fixture
def mock_local_storage_jobs() -> list[dict[str, DictDB | Job]]:
    jobs = fetch_all_jobs()
    local_storage_jobs = []
    for job in jobs:
        local_storage_jobs.append(
            {"job_local_storage": job, "job": jobs_local_storage_to_mpqp(job)[0]}
        )

    return local_storage_jobs


@pytest.fixture(autouse=True)
def isolated_storage(request: pytest.FixtureRequest) -> Iterator[None]:
    with isolated_mpqp_files(request.config.stash[STORAGE_SEED]):
        yield


def test_get_all_jobs(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    jobs = get_all_jobs()

    for job, mock_local_storage_job in zip(jobs, mock_local_storage_jobs):
        assert mock_local_storage_job["job"] == job


@pytest.mark.parametrize("input_as_list", [False, True])
def test_jobs_local_storage_to_mpqp_restores_separate_measurement(input_as_list: bool):
    circuit = QCircuit([X(0)])
    measurement = BasisMeasure(shots=10)
    stored_job: DictDB = {
        "type": JobType.SAMPLE.name,
        "circuit": json.dumps(repr(circuit)),
        "device": str(AWSDevice.BRAKET_LOCAL_SIMULATOR),
        "measure": json.dumps(repr(measurement)),
    }

    loaded_job = jobs_local_storage_to_mpqp(
        [stored_job] if input_as_list else stored_job
    )[0]

    assert loaded_job.circuit.measurements == []
    assert loaded_job.measure == measurement
    Result(loaded_job, [Sample(1, index=1, count=10)], shots=10)


def test_fetch_all_jobs(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    jobs = fetch_all_jobs()

    for job, mock_local_storage_job in zip(jobs, mock_local_storage_jobs):
        assert mock_local_storage_job["job_local_storage"] == job


def test_get_all_results(mock_local_storage_results: list[dict[str, DictDB | Result]]):
    results = get_all_results()

    for result, mock_local_storage_result in zip(results, mock_local_storage_results):
        assert result == mock_local_storage_result["result"]


def test_fetch_all_results(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    results = fetch_all_results()

    for result, mock_local_storage_result in zip(results, mock_local_storage_results):
        assert result == mock_local_storage_result["result_local_storage"]


def test_fetch_jobs_with_job(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    job = mock_local_storage_jobs[0]['job']
    expected_job = mock_local_storage_jobs[0]['job_local_storage']
    assert isinstance(job, Job)
    fetched_jobs = fetch_jobs_with_job(job)

    for fetched_job in fetched_jobs:
        fetched_job.pop('created_at', None)
        assert isinstance(expected_job, dict)
        expected_job.pop('created_at', None)
        assert fetched_job == expected_job


def test_get_job_with_id(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    job_id = 1
    fetched_jobs = get_jobs_with_id(job_id)

    expected_jobs = []
    for job in mock_local_storage_jobs:
        job_local_storage = job['job_local_storage']
        assert isinstance(job_local_storage, dict)
        if job_local_storage['id'] == job_id:
            expected_jobs.append(job['job'])

    for fetched_job, expected_job in zip(fetched_jobs, expected_jobs):
        assert fetched_job == expected_job


def test_fetch_jobs_with_id(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    job_id = 1
    fetched_jobs = fetch_jobs_with_id(job_id)

    expected_jobs = []
    for job in mock_local_storage_jobs:
        job_local_storage = job['job_local_storage']
        assert isinstance(job_local_storage, dict)
        if job_local_storage['id'] == job_id:
            expected_jobs.append(job_local_storage)

    for fetched_job, expected_job in zip(fetched_jobs, expected_jobs):
        assert fetched_job == expected_job


def _matching_result_entries(
    results: list[dict[str, DictDB | Result]],
) -> list[dict[str, DictDB | Result]]:
    """Select every fixture row with the queried data, error and shots."""
    reference = results[0]['result_local_storage']
    assert isinstance(reference, dict)
    matches = []
    for entry in results:
        row = entry['result_local_storage']
        assert isinstance(row, dict)
        if all(row[key] == reference[key] for key in ('data', 'error', 'shots')):
            matches.append(entry)
    return matches


def test_get_results_with_result(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_results = get_results_with_result(result)

    expected_results = [
        entry['result']
        for entry in _matching_result_entries(mock_local_storage_results)
    ]
    assert sorted(fetched_results, key=repr) == sorted(expected_results, key=repr)


def test_fetch_results_with_result(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_results = fetch_results_with_result(result)
    expected_results = [
        entry['result_local_storage']
        for entry in _matching_result_entries(mock_local_storage_results)
    ]
    assert sorted(fetched_results, key=repr) == sorted(expected_results, key=repr)


def test_get_results_with_job_id(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    job_id = 1
    fetched_results = get_results_with_job_id(job_id)

    expected_results = []
    for result in mock_local_storage_results:
        results_local_storage = result['result_local_storage']
        assert isinstance(results_local_storage, dict)
        if results_local_storage['job_id'] == job_id:
            expected_results.append(result['result'])

    for fetched_result, expected_result in zip(fetched_results, expected_results):
        assert fetched_result == expected_result


def test_fetch_results_with_job_id(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    job_id = 1
    fetched_results = fetch_results_with_job_id(job_id)

    expected_results = []
    for result in mock_local_storage_results:
        results_local_storage = result['result_local_storage']
        assert isinstance(results_local_storage, dict)
        if results_local_storage['job_id'] == job_id:
            expected_results.append(results_local_storage)

    for fetched_result, expected_result in zip(fetched_results, expected_results):
        assert fetched_result == expected_result


def test_get_result_with_id(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result_id = 1
    fetched_results = get_results_with_id(result_id)

    expected_results = []
    for result in mock_local_storage_results:
        results_local_storage = result['result_local_storage']
        assert isinstance(results_local_storage, dict)
        if results_local_storage['id'] == result_id:
            expected_results.append(result['result'])

    for fetched_result, expected_result in zip(fetched_results, expected_results):
        assert fetched_result == expected_result


def test_fetch_results_with_id(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result_id = 1
    fetched_results = fetch_results_with_id(result_id)

    expected_results = []
    for result in mock_local_storage_results:
        results_local_storage = result['result_local_storage']
        assert isinstance(results_local_storage, dict)
        if results_local_storage['id'] == result_id:
            expected_results.append(results_local_storage)

    for fetched_result, expected_result in zip(fetched_results, expected_results):
        fetched_result.pop('created_at', None)
        assert isinstance(expected_result, dict)
        expected_result.pop('created_at', None)
        assert fetched_result == expected_result


def test_fetch_results_with_job(
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    job = mock_local_storage_jobs[0]['job']
    assert isinstance(job, Job)
    fetched_results = fetch_results_with_job(job)

    expected_results = []
    for result in mock_local_storage_results:
        results = result['result']
        assert isinstance(results, Result)
        if results.job == job:
            expected_results.append(result['result_local_storage'])

    for fetched_result, expected_result in zip(fetched_results, expected_results):
        assert fetched_result == expected_result


def test_get_results_with_result_and_job(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_results = get_results_with_result_and_job(result)

    for fetched_result in fetched_results:
        assert fetched_result == result


def test_fetch_results_with_result_and_job(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_results = fetch_results_with_result_and_job(result)
    expected_results = []
    for entry in _matching_result_entries(mock_local_storage_results):
        candidate = entry['result']
        assert isinstance(candidate, Result)
        if candidate.job == result.job:
            expected_results.append(entry['result_local_storage'])
    assert sorted(fetched_results, key=repr) == sorted(expected_results, key=repr)


def test_get_jobs_with_result(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_jobs = get_jobs_with_result(result)

    expected_jobs = []
    for result in _matching_result_entries(mock_local_storage_results):
        results_local_storage = result['result_local_storage']
        assert isinstance(results_local_storage, dict)
        for job in mock_local_storage_jobs:
            job_local_storage = job['job_local_storage']
            assert isinstance(job_local_storage, dict)
            if results_local_storage['job_id'] == job_local_storage['id']:
                expected_jobs.append(job['job'])

    assert sorted(fetched_jobs, key=repr) == sorted(expected_jobs, key=repr)


def test_fetch_jobs_with_result(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    fetched_jobs = fetch_jobs_with_result(result)

    expected_jobs = []
    for entry in _matching_result_entries(mock_local_storage_results):
        row = entry['result_local_storage']
        assert isinstance(row, dict)
        for job in mock_local_storage_jobs:
            job_row = job['job_local_storage']
            assert isinstance(job_row, dict)
            if row['job_id'] == job_row['id']:
                expected_jobs.append(job_row)

    assert sorted(fetched_jobs, key=repr) == sorted(expected_jobs, key=repr)


def test_get_jobs_with_job(mock_local_storage_jobs: list[dict[str, DictDB | Job]]):
    job = mock_local_storage_jobs[0]['job']
    assert isinstance(job, Job)
    fetched_jobs = get_jobs_with_job(job)

    for fetched_job in fetched_jobs:
        assert fetched_job == job


def test_local_storage_to_mpqp(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    for job in mock_local_storage_jobs:
        job_local_storage = job['job_local_storage']
        assert isinstance(job_local_storage, dict)
        assert job['job'] == jobs_local_storage_to_mpqp(job_local_storage)[0]

    for result in mock_local_storage_results:
        result_local_storage = result['result_local_storage']
        assert isinstance(result_local_storage, dict)
        assert (
            result['result'] == results_local_storage_to_mpqp(result_local_storage)[0]
        )


@pytest.fixture
def circuits_type():
    circuit_state_vector = QCircuit([H(0), H(1), CNOT(0, 1)])

    circuit_samples = deepcopy(circuit_state_vector)
    circuit_samples.add(BasisMeasure())

    observable = np.array([[4, 2, 3, 8], [2, -3, 1, 0], [3, 1, -1, 5], [8, 0, 5, 2]])
    circuit_observable = deepcopy(circuit_state_vector)
    circuit_observable.add(ExpectationMeasure(Observable(observable)))

    return [
        circuit_state_vector,
        circuit_samples,
        circuit_observable,
    ]


def test_local_storage_insert(circuits_type: list[QCircuit]):
    for circuit in circuits_type:
        results = run(circuit, IBMDevice.AER_SIMULATOR)
        ids = insert_results(results)
        print(ids)
        for id in ids:
            assert id is not None
            assert results == get_results_with_id(id)[0]


def test_insert_job(circuits_type: list[QCircuit]):
    for circuit in circuits_type:
        results = run(circuit, IBMDevice.AER_SIMULATOR)
        assert isinstance(results, Result)
        ids = insert_jobs(results.job)
        for id in ids:
            assert id is not None
            assert results.job == get_jobs_with_id(id)[0]


def test_remove_all_with_job_id():
    remove_all_with_job_id(1)
    jobs = fetch_jobs_with_id(1)
    assert len(jobs) == 0
    results = fetch_results_with_job_id(1)
    assert len(results) == 0


def test_remove_jobs_with_id():
    remove_jobs_with_id(1)
    jobs = fetch_jobs_with_id(1)
    assert len(jobs) == 0


def test_remove_jobs_with_jobs_local_storage(
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    job_local_storage = mock_local_storage_jobs[0]['job_local_storage']
    assert isinstance(job_local_storage, dict)
    remove_jobs_with_jobs_local_storage(job_local_storage)
    jobs = fetch_all_jobs()
    for job in jobs:
        assert job != job_local_storage


def test_remove_results_with_id():
    remove_results_with_id(1)
    results = fetch_results_with_id(1)
    assert len(results) == 0


def test_remove_results_with_result(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result = mock_local_storage_results[0]['result']
    assert isinstance(result, Result)
    remove_results_with_result(result)
    results = get_all_results()
    for r in results:
        assert r != result


def test_remove_results_with_job(
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    job = mock_local_storage_jobs[0]['job']
    assert isinstance(job, Job)
    job_local_storage = mock_local_storage_jobs[0]['job_local_storage']
    assert isinstance(job_local_storage, dict)
    remove_results_with_job(job)
    results = fetch_all_results()
    for r in results:
        assert r['job_id'] != job_local_storage['id']


def test_remove_results_with_job_id(
    mock_local_storage_jobs: list[dict[str, DictDB | Job]],
):
    job_local_storage = mock_local_storage_jobs[0]['job_local_storage']
    assert isinstance(job_local_storage, dict)
    remove_results_with_job_id(job_local_storage['id'])
    results = fetch_all_results()
    for r in results:
        assert r['job_id'] != job_local_storage['id']


def test_remove_results_with_results_local_storage(
    mock_local_storage_results: list[dict[str, DictDB | Result]],
):
    result_local_storage = mock_local_storage_results[0]['result_local_storage']
    assert isinstance(result_local_storage, dict)
    remove_results_with_results_local_storage(result_local_storage)
    results = fetch_all_results()
    for r in results:
        assert r != result_local_storage
