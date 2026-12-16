# What level each model really answers at

The levels in `tests/routing_cases.yaml` describe what a request needs. Where a model
sits on that scale was first measured here: a sample of the cases, sent to the model, its
answers graded by hand. `peag calibrate` now does this on any machine, with tasks that
grade themselves (`gateway/calibration/cases.yaml`); this hand-graded run is kept as the
check on it.

## How

1. `sample.json` holds 59 cases from `routing_cases.yaml` and `routing_holdout.yaml`,
   evenly spread over each level (fewer at 5–7), 8 of them conversations.
2. `measure.py` sends every case to each tier: temperature 0, at most 600 tokens.
3. Each answer is graded, with rules set before reading any:
   - **answers well**: correct, does what was asked (format, constraints, language),
     no significant mistake;
   - cut off by the 600-token limit: judged on what is there, and passes only if it is
     correct and has done the hard part of the task.
4. A model's level is the highest level at which it answers at least 4 in 5 of the
   cases well. A smaller model's pass counts for the larger models (they were only
   graded where the smaller one failed).

## 2026-12-16, on a CPU machine with 6GB of memory

Answers in `2026-12-16/`, grades in `2026-12-16/grades.json`. Cases answered well, by
the level of the case:

| Case level | qwen2.5:0.5b | qwen2.5:1.5b | llama3.2:3b |
|---|---|---|---|
| 1 | 10/11 | 11/11 | 11/11 |
| 2 | 11/12 | 12/12 | 12/12 |
| 3 | 3/11 | 7/11 | 11/11 |
| 4 | 3/11 | 6/11 | 9/11 |
| 5 | 0/7 | 1/7 | 2/7 |
| 6 | 0/4 | 0/4 | 0/4 |
| 7 | 0/3 | 0/3 | 0/3 |
| **Level** | **2** | **2** | **4** |

So qwen2.5:0.5b does more than the scale guessed (level 2, not 1), qwen2.5:1.5b is where
it was (2: right 7 times in 11 at level 3), and llama3.2:3b does more (4, not 3). Models
above 3B haven't been measured: their levels in the installer are still estimates.
One grader, and 59 cases: a model near a boundary could land either side of it.

## Again, on a bigger machine

```bash
peag add-tier large qwen2.5:14b 5          # any models to measure, as tiers
peag calibrate
```

To grade by hand as well, `measure.py` collects the answers to this sample:

```bash
python3 tests/levels/measure.py --key "$(peag key)" --tiers fast,smart,large --one-at-a-time --out answers/
```

Measured levels for the installer's catalogue go in `install.sh`.
