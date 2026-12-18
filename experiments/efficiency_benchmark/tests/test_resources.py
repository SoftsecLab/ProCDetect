from efficiency_benchmark.resources import parse_compute_apps


def test_parse_compute_apps_sums_only_target_processes():
    output = "101, 1234\n102, 512 MiB\n999, 9000\nmalformed\n"
    assert parse_compute_apps(output, {101, 102}) == 1746

