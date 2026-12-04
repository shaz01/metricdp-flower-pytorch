# Q1 monitor summary (CUDA laptop)

Raw logs stay local (`~/cia-laptop/logs/q1-gpu.log`, `q1-progress.log`); this is their summary (PROTOCOL.md Section 6).

| Item | Value |
|---|---|
| Runs | 160 (128 planned + 32 declared extension `q1-gdp-r8x`), all complete on the first try; 0 failures |
| Wall clock | cost run 2026-11-30 01:55-02:10; workers 2026-11-30 10:48 to 2026-12-01 20:52 |
| GPU occupancy (at least one Q1 run on the GPU) | about 34.3 h (34.1 h workers + 0.25 h cost run) |
| Minutes with GPU utilization above 50% | 1,968 (32.8 h) |
| Summed run time | 68.0 h (159 worker runs, median 1,544 s with two runs at once, range 938-1,653 s; plus the cost run) |
| Concurrency | 2 workers, 4 parallel clients each |
| GPU power limit | 50 W except about 10:00-11:05 on 2026-11-30 (`nvidia-powerd` on, 65-80 W); mean draw while busy 50.1 W |
| GPU temperature while busy | mean 64.5 C, max 77 C (during the 80 W hour) |
| GPU memory while busy | mean 4.7 GB, max 5.5 GB (two runs) |

Cost against the roadmap: the 21 GPU-h cap and the 26.25 GPU-h escalation line were waived by the owner (ROADMAP Section
10 decision 3); at the 50 W limit Q1 used about 34 GPU-h of occupancy.
