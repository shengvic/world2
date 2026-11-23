"""The four-hour session gate includes bootstrap, not only the render loop."""


def test_bootstrap_time_counts_against_throughput_gate() -> None:
    from world2.eval.throughput import throughput_metrics

    metadata = [{"n_frames": 64}] * 1000
    # Eight minutes setup + three hours fifty-eight minutes work exceeds four hours.
    result = throughput_metrics(metadata, session_started=1000, workload_started=1480, finished=15760, n_gpus=2)
    assert result["workload_seconds"] == 14280
    assert result["session_seconds"] == 14760
    assert not result["gate_ok"]
    assert throughput_metrics(metadata, 1000, 1480, 15000, 2)["gate_ok"]
    assert not throughput_metrics(metadata[:-1], 1000, 1480, 15000, 2)["gate_ok"]
    assert not throughput_metrics([{"n_frames": 63}] * 1000, 1000, 1480, 15000, 2)["gate_ok"]
