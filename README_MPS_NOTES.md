# OpenFold on Apple Silicon (MPS) — Setup + Smoke-Test Notes (Mac Studio / M4)

This README documents the “from scratch” path we used to get **OpenFold** running on **Apple GPU (MPS)** up to the current state, including the fixes we made along the way.

> Goal: run OpenFold inference on macOS using **PyTorch MPS** (Apple GPU), avoiding CUDA and avoiding heavyweight DB/tooling during a smoke test.

---

## 0) Repo setup

```bash
git clone <YOUR_REPO_URL>
cd OpenFold-M4-GPU
```

(Repo root contains `run_pretrained_openfold.py`, `openfold/`, `environment.yml`, etc.)

---

## 1) Create a conda environment (macOS / osx-arm64 friendly)

### What went wrong with `environment.yml`
`conda env create -f environment.yml` failed due to solver conflicts on macOS (e.g., `pytorch` requiring `llvm-openmp <16` vs `hhsuite` wanting a newer `llvm-openmp`, plus `gcc=12.4` / `mkl` entries not existing on osx-arm64).

### Recommended smoke-test env (what we ended up using)
Create a lighter env that prioritizes **PyTorch + MPS** and minimal runtime deps:

```bash
conda create -n openfold-mps-infer python=3.10 -y
conda activate openfold-mps-infer

# core python deps
pip install -U pip setuptools wheel

# PyTorch for Apple Silicon (includes MPS backend)
pip install torch torchvision torchaudio
```

Verify MPS:

```bash
python -c "import torch; print('torch', torch.__version__); print('mps:', torch.backends.mps.is_available())"
```

---

## 2) Fix: OpenMP / libomp crash on `import torch`

We encountered:

```
OMP: Error #15: Initializing libomp.dylib, but found libomp.dylib already initialized.
Abort trap: 6
```

Workaround used to proceed:

```bash
export KMP_DUPLICATE_LIB_OK=TRUE
```

Re-check torch import:

```bash
python -c "import torch; print('torch ok', torch.__version__); print('mps', torch.backends.mps.is_available())"
```

> Note: this workaround can hide real OpenMP runtime conflicts. It’s OK for a local smoke test, but long-term you’d want to reconcile OpenMP runtimes to avoid duplicate loading.

---

## 3) Install the repo (editable)

From the repo root:

```bash
pip install -e . --no-build-isolation
```

If pip reports missing `torch` during build hooks, it usually means torch wasn’t installed/visible in the env; install torch first (Step 1).

---

## 4) Download AlphaFold (JAX) params that OpenFold imports

OpenFold expects JAX `.npz` parameter files at:

```
openfold/resources/params/params_model_1.npz
```

### We downloaded manually (macOS-safe)
The included shell script relied on GNU options / aria2 and broke on macOS. Manual path worked:

```bash
mkdir -p openfold/resources/params

curl -L https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar -o /tmp/alphafold_params.tar
mkdir -p /tmp/af_params
tar -xf /tmp/alphafold_params.tar -C /tmp/af_params
```

Find the extracted params directory and copy model weights:

```bash
find /tmp/af_params -name "params_model_1.npz"
# then copy from the discovered path:
cp <FOUND_PATH>/params_model_1.npz openfold/resources/params/
```

Optional (copy all models):

```bash
find /tmp/af_params -name "params_model_*.npz" -exec cp {} openfold/resources/params/ \;
```

Verify:

```bash
ls -lh openfold/resources/params/params_model_1.npz
```

---

## 5) Prepare input FASTA directory

The runner expects a **directory** of fasta files (one sequence per file). We used:

- `Bam35DNApol.fasta`

Create a directory and place FASTA inside:

```bash
mkdir -p ./fastas
cp Bam35DNApol.fasta ./fastas/
```

---

## 6) Major code fixes we made

### 6.1 `openfold/utils/rigid_utils.py` indentation bug
At one point the file had an indentation error around `Rotation.to()` / `Rotation.detach()` (the `def to(...)` accidentally fell out of the class). We fixed by indenting `def to(...)` to match other class methods and ensuring tabs were replaced with spaces.

Quick validation used:

```bash
python -m tabnanny -v openfold/utils/rigid_utils.py
python -c "from openfold.utils.rigid_utils import Rotation, Rigid; print('rigid_utils OK')"
```

### 6.2 Avoid heavy “relax” dependency during help/import
Initially `--help` failed because `pdbfixer` wasn’t installed (Amber relax import chain). For the smoke test we rely on `--skip_relaxation` to avoid needing OpenMM/pdbfixer.

### 6.3 Templates/MSA tools were being forced (HHsearch/kalign/DBs)
Even with “single sequence” settings, the pipeline attempted to run HHsearch/template parsing and needed DB paths + external binaries. We added a smoke-test path (`--skip_templates`) that bypasses templates and DB-backed alignments so we can test MPS inference.

---

## 7) Create an empty alignments directory (to skip alignment generation)

The script expects a per-sequence subfolder under the alignments root (tag name = FASTA file base name). For `Bam35DNApol.fasta`, tag is `Bam35DNApol`.

```bash
mkdir -p ./alignments_empty/Bam35DNApol
```

---

## 8) Current smoke-test command (where we ended)

This is the command we reached that runs model inference on **MPS** (until it may hit MPS OOM for long sequences):

```bash
python run_pretrained_openfold.py \
  ./fastas \
  ./whatever \
  --skip_templates \
  --skip_relaxation \
  --model_device mps \
  --use_precomputed_alignments ./alignments_empty \
  --output_dir ./out_mps_test
```

Notes:
- `./whatever` can be any existing folder because templates are skipped in this smoke-test path.
- `--skip_relaxation` avoids OpenMM/pdbfixer requirements.
- `--use_precomputed_alignments` avoids running HHsuite/jackhmmer/hmmsearch.

---

## 9) Known issues at this point

### 9.1 MPS out-of-memory on long proteins
For long sequences (like ~735 aa), the model can OOM on MPS during evoformer attention.

### 9.2 Long-sequence mode vs DeepSpeed
`--long_sequence_inference` enabled memory options but also toggled a config that demanded DeepSpeed DS4Science. We modified `openfold/config.py` so that if DS4Science isn’t installed it disables `use_deepspeed_evo_attention` instead of raising.

### 9.3 PyTorch 2.9 indexing warnings
You may see warnings like:

```
Using a non-tuple sequence for multidimensional indexing is deprecated...
```

These are warnings and don’t stop execution.

---

## 10) Recommended next steps (when you resume)

1. **Reduce memory**:
   - try `--precision fp16` (if stable) or `bf16`
   - ensure long-seq memory optimizations do not require DeepSpeed
   - reduce recycle count / chunk sizes if your code exposes those knobs

2. **Confirm MPS usage**:
   - Activity Monitor → Window → GPU History
   - during inference, GPU activity should spike

3. **Validate with a shorter FASTA first**
   - confirm end-to-end success on a shorter protein, then move back to Bam35.

---

## 11) Quick troubleshooting checklist

- Torch crashes on import → `export KMP_DUPLICATE_LIB_OK=TRUE`
- Missing `params_model_1.npz` → download tar + copy into `openfold/resources/params/`
- Alignment/HHsearch DB errors → use `--use_precomputed_alignments` with `./alignments_empty/<TAG>/`
- Template errors → ensure `--skip_templates` smoke-test path is enabled
- MPS OOM → reduce precision, enable memory-saving options, try shorter sequence

---

## 12) Paths used in this setup

- `./fastas/` — input FASTA directory (one FASTA per file)
- `./alignments_empty/Bam35DNApol/` — placeholder to bypass DB alignment tools
- `openfold/resources/params/params_model_1.npz` — AlphaFold JAX weights for model 1
- `./out_mps_test/` — output directory


## **Last working command that causes memory crash on GPU:**

python run_pretrained_openfold.py   ./fastas   ./whatever   --skip_templates   --skip_relaxation   --model_device mps   --use_precomputed_alignments ./alignments_empty   --output_dir ./out_mps_test

**It is a good sign because that means we're able to inteact with the GPU, but we need to set a limit to not crash**, and I am also wary that maybe the GPU is not being used correctly to calculate the amino acid transformations. We will have to check the results, but it is also taking too long. Realistically it should take 1-10 minutes, but it felt like it was taking upwards of 10, maybe more.