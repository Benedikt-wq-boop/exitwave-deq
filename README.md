# exitwave-deq

Code for the master thesis on exit-wave reconstruction in transmission electron microscopy (TEM) with an
implicit (deep-equilibrium) layer, whose dictionary is trained by certified Jacobian-free backpropagation.

- `CLAUDE.md`: what is where, the mathematics-to-code mapping, conventions, invariants and open tasks.
- `docs/notes/findings.md`: experimental findings.
- `docs/`: the thesis (Chapters 1–5) and Chapter 6 (implementation and results).

## Set up

1. Install Python 3.10 or newer (python.org). Tkinter, needed for the option window, is included on Windows and
   macOS; on Linux also install `python3-tk` (e.g. `sudo apt install python3-tk`).
2. Get the code and install the dependencies (PyTorch and pytest; CPU PyTorch is enough):
   ```
   git clone https://github.com/<your-username>/exitwave-deq.git
   cd exitwave-deq
   pip install -r requirements.txt
   ```
3. Check the installation:
   ```
   pytest -q tests
   ```
   All tests should pass (about 10 s). Use `pytest -q tests`, not a bare `pytest -q`: the latter also collects
   `experiments/dist_test.py`, which reads command-line arguments when imported and fails.

All commands are run from the repository root.

## The option window (2D TEM reconstruction)

```
python experiments/tem2d_gui.py
```

Simulates TEM defocus series of 2048 × 2048 pixels from exit waves of a chosen distribution, trains the
dictionary, and tests the trained model on new images.

- **Getting started** (top left): hover for the steps, click for a full guide.
- **"?" buttons and the Help menu**: how errors and noise are computed, what each parameter does.
- **Memory**: the label under the instrument settings shows the estimated peak memory for the chosen grid
  n × n. The default n = 64 needs about 4 GB; n = 32 with a 512 × 512 detector runs in seconds.
- **Output**: every session writes `results/tem2d_gui_<session>.json` (all numbers) and SVG figures to
  `results/figures/`. These files are not tracked by git (see `.gitignore`); keep one with
  `git add -f <file>`.

## Experiments

Research scripts in `experiments/` write their raw numbers to `results/*.json`, the inputs of the tables in the
thesis. Main entry points:

```
python experiments/chapter_runs.py train 256    # Chapter 6 training table (about 30 s)
python experiments/dist_test.py forward 256     # other exit-wave distributions
python experiments/tem2d.py                     # 2048² images -> n × n reconstruction, command-line version
python experiments/tem2d_bias.py                # shrinkage bias vs. nu, with Gaussian noise
python experiments/tem2d_noise.py               # Poisson noise on the 2048² detector, band-limit filter
python experiments/soft_check.py                # soft threshold instead of smooth shrinkage
```

## Layout

```
exitwave/       the method: forward operator, implicit layer, anchors, certified training, 2D workflow, figures
tests/          correctness checks (closed forms vs. autograd / finite differences, bounds, workflow)
experiments/    research scripts and the option window
results/        JSON outputs of the experiments
docs/           thesis, Chapter 6, notes
```

Details for every file: `CLAUDE.md`.

## Using it with Claude Code

Open the folder in VS Code (File › Open Folder) and start Claude Code. It reads `CLAUDE.md` automatically; the
rest of the context is in `docs/`. Example prompts for the open tasks listed in `CLAUDE.md`:

- "Read CLAUDE.md and docs/notes/findings.md, then summarise the open tasks and propose a plan for task 2
  (dictionary learning that finds structure)."
- "Implement the O(m²N) batch norm of Lemma 6.8 in certified_direction and verify it against the dense S."
- "Implement the phase normalisation with a = e₀ (open task 5) and compare it with a = 1/√N on weak phase objects."
