# Event Factuality under Implicative Verbs in a RoBERTa Classifier

Yixiang Liu · University of Rochester · LING 482

Does a RoBERTa classifier assign the same certainty to events under *managed to* and *succeeded in*? Does negating *manage* and *fail* reverse predicted occurrence? We compare edited MAVEN-FACT sentences across three training seeds. Evidence masking and separate-clause negation are supporting checks for seed 42.

## Paper results

[Aggregate contrast results](results/contrast_summary.csv) give each seed, the mean and sample SD. The strict subset overlaps the original contexts. Keep the sets separate.

| Paper | Code in `src/` | Reading the results |
|---|---|---|
| Table 1 | Contrast evaluators below | Original / strict / new contexts: lexical 14 / 10 / 14, matrix 13 / 10 / 12. The 218 distinct inputs include 28 unlabeled attempts. |
| Figure 1, Tables 2 and 5 | `contrast_summary.py` | Filter count rows by condition and seed. Figure 1 uses original and new contexts. Lexical gaps are percentage points. Matrix effects use score units. |
| Tables 3 and 4 | `train_seed.py`, `train.py`, `eval.py` | Select by dev macro-F1. Average per-class validation scores across runs and compute sample SD on the three F1 scores. |
| Table 6 | Contrast evaluators | Seed 42, 10,000 bootstrap draws of whole contexts. Lexical gaps here use probability units. |
| Table 7 | `contrast_summary.py` | Exploratory polarity adds PS+ and subtracts PS- from the CT+ minus CT- score. Pair counts require both expected signs. Uu has zero weight and fails the sign check. |
| Table 8 | `masking.py`, `audit_same_side.py`, `analyze_results.py` | Evidence masking and matched controls with document bootstrap. |
| Table 9 | `cplus01_extract.py`, `cplus01_counts.py` | Training labels and expected sampling shares for affirmative direct verbal complements. |

## Offline checks

Run from the repository root with Python 3.11. No models or datasets are needed. The C+06 suite includes the C+02–04 checks.

~~~powershell
python -B src/cplus01_extract.py --self-test
python -B src/cplus06_eval.py --self-test
~~~

## Setup

Use a fresh copy for every run. Run the applicable blocks below in one Windows PowerShell session from the project root. The observed environment used Python 3.11.15 and CUDA 12.8 PyTorch. Direct dependencies and selected model-loading packages are pinned. Drivers, transitive packages and the original base revision remain unpinned. A clean installation has not been tested.

~~~powershell
$ErrorActionPreference = 'Stop'
foreach ($dir in '.venv','data/processed','models','outputs') {
    if (Test-Path -LiteralPath $dir) { throw "Existing $dir. Use a new copy." }
}
py -3.11 -m venv .venv
if ($LASTEXITCODE) { throw 'Environment creation failed' }
$py = '.\.venv\Scripts\python.exe'
function Invoke-MavenPython {
    & $py -B @args
    if ($LASTEXITCODE -ne 0) { throw 'Stop and preserve this run directory' }
}
Invoke-MavenPython -m pip install torch==2.11.0+cu128 --index-url https://download.pytorch.org/whl/cu128
Invoke-MavenPython -m pip install -r requirements.txt
Invoke-MavenPython -m pip check
~~~

## Inputs and preprocessing

Obtain train.jsonl and valid.jsonl from the [MAVEN-FACT data folder](https://drive.google.com/drive/folders/1GP8cdPlcUx5Om-lQse11LTDU-QFeAMom) under the provider's terms. See [Li et al. (2024)](https://aclanthology.org/2024.findings-emnlp.651/). Place both files under data/. Preserve encoding, ordering, line endings and final newlines. Python source uses LF in Git. Preserve the original bytes of local research inputs. Stop on any byte mismatch, including platform-dependent newline differences.

~~~powershell
function Assert-MavenDigest($File, $Expected) {
    if ((Get-FileHash -LiteralPath $File -Algorithm SHA256).Hash -ne $Expected) { throw "Digest mismatch in $File" }
}
Assert-MavenDigest data/train.jsonl '190522b44f0702af030161924d7cb94c4a06bd5d6e2b40d79f8f1eaa5886bab7'
Assert-MavenDigest data/valid.jsonl '396fcf0779b67f0229f2cdaad4df0771682d9238a94b082d61659059b8dc7cff'
Invoke-MavenPython src/inspect_data.py
if (Test-Path data/processed) { throw 'Existing split' }
Invoke-MavenPython src/preprocess.py
Assert-MavenDigest data/processed/train.jsonl 'e86013e4eb13346678e78df88863f5633f6d000af71ac3e167a2b7cf2f32317e'
Assert-MavenDigest data/processed/dev.jsonl '8875e8c977daa38939a050961ea7157a749032b695d1856e9d7365b17c3f4f7f'
Assert-MavenDigest data/processed/valid.jsonl '2458c99c8c8b0ee75551b4084d2ca420b16507dd2a917fb8589a400c733587b5'
New-Item -ItemType Directory -Path outputs
~~~

Preprocessing marks sentence-level event targets. Dev contains training documents where the first four bytes of SHA-256 of the UTF-8 document ID, interpreted as a big-endian integer, are divisible by ten. Official validation remains separate. Expected train, dev and validation counts are 67,206, 6,733 and 17,780 mentions.

## Training and evaluation

The seed runner sets the four RNG calls in the original trainer in memory and refuses an existing checkpoint directory. Training uses three epochs of AdamW at 2e-5, gradient clipping at 1.0, CUDA mixed precision, batch sizes 8/16, maximum length 192 and inverse square-root class frequency sampling with replacement. Only a strict improvement in dev macro-F1 saves a checkpoint.

Provision FacebookAI/roberta-base and its fast tokenizer. Runs 43 and 44 used revision e2da8e2f811d1448a5b465c236feacd80ffbac7b. Seed 42 did not record the revision. Fresh training may yield different results.

~~~powershell
foreach ($seed in 42,43,44) {
    $valid = "outputs/valid_seed$seed.json"
    if (Test-Path $valid) { throw 'Existing evaluation' }
    Invoke-MavenPython src/train_seed.py $seed
    Invoke-MavenPython src/eval.py --checkpoint "models/seed$seed" --split valid --output $valid
}
~~~

## Seed 42 evidence masking

Run once in the fresh workspace after training. The core writers can overwrite files.

~~~powershell
if (Get-ChildItem outputs -Filter 'masking*') { throw 'Existing masking results' }
$ck = 'models/seed42'
Invoke-MavenPython src/masking.py --checkpoint $ck --split valid --limit 0 --n-controls 1 --output outputs/masking_full_valid.csv
Invoke-MavenPython src/analyze_results.py --input outputs/masking_full_valid.csv --output outputs/masking_full_valid_summary.json --bootstrap 10000
Invoke-MavenPython src/audit_same_side.py --checkpoint $ck --split valid --output outputs/masking_full_valid_same_side.csv
Invoke-MavenPython src/analyze_results.py --input outputs/masking_full_valid_same_side.csv --output outputs/masking_full_valid_same_side_summary.json --bootstrap 10000
~~~

The analysis resamples whole documents using 10,000 draws and base seed 42. For a matched comparison use original_control_difference and difference from the same rows of the same-side CSV. Eligibility differs across files.

## Training-corpus audit

After preprocessing, run these two commands once. The first writes local candidates. The second prints aggregate counts and expected sampling shares, using the original model-assisted decisions keyed to the SHA-256-locked candidate order. Expected shares do not measure realized training draws.

~~~powershell
Invoke-MavenPython src/cplus01_extract.py
Invoke-MavenPython src/cplus01_counts.py
~~~

## Recompute the contrast summary

Run `python -B src/contrast_summary.py` to print CSV from saved predictions. For NN = 03 (matrix), 04 (affirmative) and 06 (new contexts), supply:

- `outputs/cplusNN_results_v1/summary.json` and `predictions.csv` in the same directory for seed 42.
- `outputs/seed_check_v1/seed{43,44}/cplusNN_raw.csv` for the additional runs.

Keep the 26 shared original strings in their respective comparisons. The script checks input alignment and calculates paired differences within each seed before summarizing across seeds.

## Contrast scoring

Use CUDA, the seed 42 checkpoint at `models/roberta-full-v1/`, processed validation data and the study inputs listed below. Use a separate workspace with an empty destination for each run.

| Stage | Additional inputs under `outputs/` | Command after setup |
|---|---|---|
| Original contrasts | `extension_c_contrasts_final_v2.csv` | `Invoke-MavenPython src/extension_c.py --check-only`, then remove the flag to score |
| Clause order | `cplus02_v1/` reviewed contrasts, protocol, review log and validation summary, C v2 group metrics | `Invoke-MavenPython src/cplus02_eval.py` |
| Matrix negation | `cplus03_v1/` reviewed contrasts and protocol | `Invoke-MavenPython src/cplus03_eval.py` |
| Affirmative constructions | `cplus04_v1/` reviewed contrasts and protocol | `Invoke-MavenPython src/cplus04_eval.py` |
| New context selection | `cplus06_v1/` lexical and scope candidates, screening log and excluded documents | `Invoke-MavenPython src/cplus06_extract.py` |
| New context scoring | Version 3 inputs and references below | `Invoke-MavenPython src/cplus06_eval.py` |

C+02–04 also read the original C v2 contrast file and archived `extension_c_v2/predictions.csv`. Keep the C+04 module beside the other evaluators.

C+06 recruitment prints corpus-derived text. Keep that output local. C+06 scoring checks `cplus06_v3/validation_summary.json` against the original v1/v2 files, approved v3 inputs, raw and processed validation, model metadata and a separate review record. It needs archived summaries from C v2 and C+02–04. Preserve the exact v3 directory contents. Use only trusted local archives.

## References

- [Li et al. (2024), MAVEN-FACT](https://aclanthology.org/2024.findings-emnlp.651/)
- [DeYoung et al. (2020), ERASER](https://aclanthology.org/2020.acl-main.408/)
- [RoBERTa-base model card](https://huggingface.co/FacebookAI/roberta-base)

## License

The original project code and accompanying documentation are available under the [MIT License](LICENSE). Datasets, pretrained models, third-party dependencies and private research records are outside this grant.
