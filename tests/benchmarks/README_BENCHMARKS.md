# Benchmarks and profiling

We use `pytest` to run tests and integrate benchmarks with `pytest-benchmark` and `CProfile`.

These can be easily run using the Makefile in the project root, by calling `make bench`, `make profile`, or `make profile-viz` from there.

## Quick Guide

By default benchmarks don't run (`--benchmark-skip` in `pyproject.toml`), need to use `--benchmark-only` or `--benchmark-enable` flags when running pytest.


### CProfile
To run them with CProfile use `--benchmark-cprofile=cumtime`. Options to sort are `ncalls_recursion`, `ncalls`, `tottime`, `tottime_per`, `cumtime`, `cumtime_per`, and `function_name`. In the Makefile, the sort can be changed with `PROFILE_SORT=tottime` or similar.


To crop the profiling results use `--benchmark-cprofile-top=10`. In the Makefile this is controlled by `PROFILE_TOP`.

To save the profiling files use `--benchmark-cprofile-dump=NAME`, which creates files under `.profiles`. The `PROFILE_TAG` variable is used as the prefix, so `PROFILE_TAG=v2` will keep a separate set of dumps from `PROFILE_TAG=latest`.



#### Terminal stats

`make profile` prints `pstats` output in the terminal for the existing dump files without rerunning the benchmark.

#### Dashboard

`make profile-viz` opens a small local dashboard with a dropdown of all `.prof` files in `.profiles`. Selecting a file starts SnakeViz for that dump, embeds the result in an iframe, and closes the previous SnakeViz process before launching the new one.
