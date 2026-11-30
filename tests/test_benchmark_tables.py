from types import SimpleNamespace

from scripts.collect_benchmark_tables import StageProfiler, git_info


class FakeProcess:
    def memory_info(self):
        return SimpleNamespace(rss=4 * (1024 ** 3))


class FakePsutil:
    def Process(self, _pid):
        return FakeProcess()


def test_stage_profiler_reports_time_rss_and_record_throughput():
    profiler = StageProfiler(FakePsutil(), interval=0.001)

    with profiler.measure("synthetic_stage") as measured:
        measured["records"] = 20

    result = profiler.formatted()["synthetic_stage"]
    assert result["calls"] == 1
    assert result["records_processed"] == 20
    assert result["time_seconds"] >= 0
    assert result["peak_rss_gb_sampled"] == 4.0
    assert result["throughput_records_per_second"] > 0


def test_git_info_does_not_claim_clean_when_git_is_unavailable(tmp_path):
    result = git_info(tmp_path)
    assert result["is_working_tree_clean"] is None
