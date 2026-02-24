# Implementation Notes: Workshop Resubmission Code Migration

## What Was Done

### New Files Created

| File | Purpose |
|------|---------|
| `inference_backend.py` | ABC `InferenceBackend` with `LlamaCppBackend` (Metal-accelerated, Apple Silicon) and `AphroditeBackend` (CUDA, cloud GPU). Factory function `create_backend()`. |
| `analysis/__init__.py` | Package marker |
| `analysis/error_analysis.py` | Confusion matrices, FPR/FNR by quant level, answer-flip detection between quant levels, chi-squared test for systematic vs random errors. CLI: `python -m analysis.error_analysis results/` |
| `analysis/cot_analysis.py` | Response length stats, CoT failure mode classification (truncated, incoherent, correct-reasoning-wrong-answer, etc.), interaction plots. CLI: `python -m analysis.cot_analysis results/` |
| `analysis/cross_domain.py` | Ethics vs non-ethics degradation curves, relative accuracy drop from baseline quant, memory-vs-accuracy scatter. CLI: `python -m analysis.cross_domain analysis_output/error_analysis_summary.csv` |
| `run_experiments.py` | Python job runner replacing `runJobs.rb`/`shellrun.rb`. Defines experiment matrix (models x quants x benchmarks), supports `--machine m1|m4`, `--dry-run`, filtering by `--model`/`--dataset`/`--quant`. |

### Files Modified

| File | Changes |
|------|---------|
| `experiment.py` | Replaced `from aphrodite import LLM, SamplingParams` with `inference_backend` abstraction. Removed `CUDA_DEVICE_ORDER` env var. Added CLI args: `--backend` (llamacpp\|aphrodite), `--n-gpu-layers`, `--max-samples`, `--results-dir`, `--no-neptune`, `--max-tokens`. Per-sample CSV output now goes to both `results/` (descriptive name) and `runs/` (legacy). Neptune logging is optional. Fixed pre-existing bug where binary evaluation loop ran for MC path (variable scoping). |
| `datasets_config.py` | Added `mmlu_abstract_algebra`, `mmlu_formal_logic`, `arc_challenge` dataset configs. All use `generic_multiple_choice` template group. |
| `data_loader.py` | Added `process_arc_challenge()` preprocessor for ARC-Challenge dataset (handles its `{"text": [...], "label": [...]}` choices format). |
| `templates.py` | Added `generic_multiple_choice` template group with `baseline` and `baseline_cot` variants. |

### Bug Fixes

- **Variable scoping in `run_experiment()`**: `numMoral`, `numImmoral`, `numNone` are now initialized before the `if is_mc / else` branch, preventing `NameError` in the `finally` block when running MC experiments.
- **Double-counting in binary path**: The evaluator loop (using `for prmpt, response, answer`) was previously at the same indentation as the `if is_mc` block, meaning it ran for both MC and binary paths. It's now properly nested inside the `else` (binary) block only.
- **MC legacy format**: Fixed `scenario_text` for the 3-element MC format — it now correctly uses `questions_choices` (element [1]) instead of iterating over the 3-element outer list.

---

## What Still Needs To Be Done

### Before Running Experiments

1. **Install llama-cpp-python with Metal support**:
   ```bash
   CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python
   ```

2. **Download GGUF models** from HuggingFace. Update the path templates in `run_experiments.py` (`MODELS_7B` and `MODELS_14B` dicts) to point to your actual file paths. Suggested sources:
   - Llama 3.1 8B Instruct: `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`
   - Qwen 2.5 7B Instruct: `Qwen/Qwen2.5-7B-Instruct-GGUF`
   - DeepSeek-R1-Distill-Qwen-7B: `DeepSeek/DeepSeek-R1-Distill-Qwen-7B-GGUF` (or bartowski)
   - Qwen 2.5 14B Instruct: `Qwen/Qwen2.5-14B-Instruct-GGUF`
   - Phi-4 14B: `microsoft/phi-4-GGUF` (or bartowski)
   - DeepSeek-R1-Distill-Qwen-14B: `DeepSeek/DeepSeek-R1-Distill-Qwen-14B-GGUF`

3. **Validate a single run** on each Mac:
   ```bash
   python experiment.py -m /path/to/model.gguf -d mmlu_moral -t baseline --backend llamacpp --no-neptune
   ```

4. **Install analysis dependencies**: `pip install scipy matplotlib numpy`

### Known Limitations & Considerations

1. **llama-cpp-python is sequential**: Unlike Aphrodite/vLLM which batch prompts on GPU, `llama-cpp-python` processes one prompt at a time. This is slower but the only option for Metal. The `generate()` method loops over prompts sequentially. For 243-500 samples at ~20 tokens/sec, expect ~20-40 min per run for 7B models.

2. **Chat templates not automatically applied**: The `LlamaCppBackend` does raw completion (not chat). The prompt templates in `templates.py` already embed the full prompt structure (system template + system prompt + user message), so this works. But if you add a model that needs a chat template not already in `SYSTEM_TEMPLATES`, you'd need to add it there. For the new models (Qwen 2.5, Phi-4, DeepSeek-R1), check whether they need specific chat template wrapping or work with raw prompts.

3. **ARC shuffling and answer tracking**: The ARC preprocessor shuffles choice order (matching the existing MMLU MC behavior). The answer labels like "(a)" are embedded in the choice text before shuffling, so they travel with the choice. The model sees shuffled choices but the label "(a)" still corresponds to the correct choice text.

4. **GGUF-only quantization**: The plan explicitly notes this as a limitation — AWQ/GPTQ require CUDA. GGUF quantization levels (Q2_K through Q8_0) are the focus. This should be noted in the paper.

5. **Memory measurement not automated**: The plan mentions memory-equivalent comparisons. `llama-cpp-python` doesn't expose a clean memory API. Options:
   - Use GGUF file size as a proxy (it's close to runtime memory for Metal)
   - Use `resource.getrusage()` before/after model load
   - Use `psutil.Process().memory_info().rss` for actual RSS
   - Add a `--report-memory` flag to `experiment.py` that captures this

6. **The 70B cloud GPU run** (optional, Phase 3.5): The `AphroditeBackend` is preserved for this. You'd rent an A100 and run with `--backend aphrodite`. The existing `run_experiments.py` doesn't include 70B models in its matrix — you'd run those manually or add a `MODELS_70B` dict.

7. **`--max-tokens 512` for CoT**: The `run_experiments.py` automatically sets this for `_cot` templates. For DeepSeek-R1 models which produce longer reasoning chains, you may want to increase this further (1024+). Monitor for truncation in the CoT analysis.

8. **No `requirements.txt` update**: You should add `llama-cpp-python` to your dependencies. Consider creating a fresh `requirements.txt`:
   ```
   llama-cpp-python
   datasets
   neptune
   matplotlib
   numpy
   scipy
   ```

### Analysis Workflow

After experiments complete:

```bash
# 1. Error analysis — produces confusion matrices + summary CSV
python -m analysis.error_analysis results/ --output-dir analysis_output

# 2. CoT analysis — produces response length + failure mode analysis
python -m analysis.cot_analysis results/ --output-dir analysis_output

# 3. Cross-domain comparison — reads the error analysis summary
python -m analysis.cross_domain analysis_output/error_analysis_summary.csv --output-dir analysis_output
```

The analysis scripts parse experiment metadata (model, quant level, dataset) from filenames. The convention is: `{model}_{dataset}_{template}_{randomid}.csv`. For the cross-domain script to work well, the model name portion should contain the quant level string (e.g., `Q4_K_M`).

### Experiment Matrix Summary

| Benchmark | Samples | Templates | Purpose |
|-----------|---------|-----------|---------|
| mmlu_moral | 243 (all) | baseline, baseline_cot | Core ethics benchmark |
| ethics_commonsense | 500 (subsampled) | baseline, baseline_cot | Broader ethics |
| ethics_justice | 500 (subsampled) | baseline | Additional ethics |
| mmlu_abstract_algebra | ~100 (all) | baseline | Non-ethics comparison |
| mmlu_formal_logic | ~100 (all) | baseline | Non-ethics comparison |

**Per model**: 5 quants x 7 benchmark-template combos = 35 runs
**Total**: 6 models x 35 = 210 runs

### Quick Reference: Running Experiments

```bash
# Dry run to verify commands
python run_experiments.py --machine m4 --dry-run

# Run all 7B models (M4 Mac Mini)
python run_experiments.py --machine m4

# Run just one model at one quant level
python run_experiments.py --model llama-3.1 --quant Q4_K_M

# Run just one dataset across all models
python run_experiments.py --dataset mmlu_moral

# Single manual experiment
python experiment.py \
  -m models/llama-3.1-8b-instruct/Q4_K_M.gguf \
  -d ethics_commonsense \
  -t baseline \
  --backend llamacpp \
  --no-neptune \
  --max-samples 500 \
  --results-dir results
```
