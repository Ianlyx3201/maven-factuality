# MAVEN-FACT event factuality pipeline

Does masking annotated factuality evidence change a classifier's gold-label probability more than masking a control span in the same sentence? The core pipeline fine-tunes RoBERTa on marked event sentences without evidence annotations as input features. It compares two masks matched on source-token count and approximately on distance to the event. The extension scripts test targeted changes to negation and embedding constructions.

## What can be run

| Route | Required resources | Scope |
|---|---|---|
| Synthetic checks | Python 3.11 standard library | Candidate rules and contrast metrics |
| Fresh core run | MAVEN-FACT train and validation files, RoBERTa-base, dependencies below | Train, classify, mask and bootstrap |
| C+01 counts | Exact preprocessed data and Stage A candidates | Replay fixed review categories and expected sampler shares |
| Archived scoring | Authorized frozen inputs, original model bundle and CUDA | C v2, C+02, C+03, C+04 and C+06 |

All scripts are in `src/`. Keep corpus files in `data/`, checkpoints in `models/`, and experiment files in `outputs/`. These local directories are excluded from Git. The repository does not distribute the frozen inputs or model. Fresh training cannot regenerate the curated stimuli.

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

## Choose one route

**Fresh training.** Provision FacebookAI/roberta-base and its fast tokenizer through authorized access or a compatible cache. Training uses seed 42, square-root sampling, maximum length 192 and learning rate 2e-5. A strict improvement in five-label dev macro-F1 replaces the best checkpoint during the three epochs. New weights and the selected epoch can differ from the archive.

~~~powershell
if ((Test-Path models) -or (Test-Path outputs/full_training_v1.log)) { throw 'Existing training artifacts' }
Invoke-MavenPython -u src/train.py --epochs 3 --batch-size 8 --sampling sqrt --log-every 200 --output-dir models/roberta-full-v1 | Tee-Object -FilePath outputs/full_training_v1.log
~~~

**Archived replay.** Skip training. Supply the authorized epoch-2 bundle at models/roberta-full-v1/ including the files checked below plus tokenizer_config.json, special_tokens_map.json, added_tokens.json, vocab.json and merges.txt. Preserve training_metrics.json for provenance. These fingerprints identify the observed archive. Weight identity at historical inference time remains unverified.

~~~powershell
Assert-MavenDigest models/roberta-full-v1/model.safetensors '64fc785fdffa693b436208ceb3de9536d08f467f0cc45eedb82cfaac65778bcc'
Assert-MavenDigest models/roberta-full-v1/config.json 'e26034ccd7cb18ac42a9985f555c71cc2250e3a6f9a20cb4ad1c5df1bf3c824d'
Assert-MavenDigest models/roberta-full-v1/tokenizer.json 'f0ba0ec573d7e1996324c4b39721d3ae8cb0c8572c9264814ec8f948b508c0e5'
~~~

## Evaluation, masking and bootstrap

Run once after either route. Core writers can overwrite existing files. Use an exclusive workspace. The label order is CT+, CT-, PS+, PS-, Uu.

~~~powershell
if (Get-ChildItem outputs -Force | Where-Object { $_.Name -ne 'full_training_v1.log' }) { throw 'Existing results' }
$ck = 'models/roberta-full-v1'
Invoke-MavenPython src/eval.py --checkpoint $ck --split dev --audit-train --output outputs/eval_full_dev.json
Invoke-MavenPython src/eval.py --checkpoint $ck --split valid --output outputs/eval_full_valid.json
foreach ($split in 'dev','valid') {
    $stem = "outputs/masking_full_$split"
    Invoke-MavenPython src/masking.py --checkpoint $ck --split $split --limit 0 --n-controls 1 --output "$stem.csv"
    Invoke-MavenPython src/analyze_results.py --input "$stem.csv" --output ($stem + '_summary.json') --bootstrap 10000
}
Invoke-MavenPython src/audit_same_side.py --checkpoint $ck --split valid --output outputs/masking_full_valid_same_side.csv
Invoke-MavenPython src/analyze_results.py --input outputs/masking_full_valid_same_side.csv --output outputs/masking_full_valid_same_side_summary.json --bootstrap 10000
~~~

The analysis resamples whole documents using 10,000 draws and base seed 42. For a matched comparison use original_control_difference and difference from the same rows of the same-side CSV. Eligibility differs across files.

## Training-corpus audit

After preprocessing, run these two commands once. The first writes local candidates. The second prints aggregate counts and expected sampling shares, using the original model-assisted decisions keyed to the SHA-256-locked candidate order. It omits contextual review notes and does not regenerate the private adjudication records. Expected shares do not measure realized training draws.

~~~powershell
Invoke-MavenPython src/cplus01_extract.py
Invoke-MavenPython src/cplus01_counts.py
~~~

## Archived contrast scoring

These commands describe the historical workflow for holders of the approved inputs. To ask about access, open a repository issue specifying the stage and file names without posting any text or predictions. Availability depends on permission to share the relevant materials. Public code alone cannot perform an exact replay.

Work in isolated copies with an empty destination for each job. Use the archived bundle, processed validation split and original input bytes. Do not run on the reference archive. Saved protocol text describes historical decisions. New runs do not confer new approvals.

| Stage | Additional inputs under `outputs/` | Command after setup |
|---|---|---|
| C v2 | `extension_c_contrasts_final_v2.csv` | `Invoke-MavenPython src/extension_c.py --check-only`, then remove the flag to score |
| C+02 | `cplus02_v1/` reviewed contrasts, protocol, review log and validation summary, C v2 group metrics | `Invoke-MavenPython src/cplus02_eval.py` |
| C+03 | `cplus03_v1/` reviewed contrasts and protocol | `Invoke-MavenPython src/cplus03_eval.py` |
| C+04 | `cplus04_v1/` reviewed contrasts and protocol | `Invoke-MavenPython src/cplus04_eval.py` |
| C+06 recruitment | `cplus06_v1/` lexical and scope candidates, screening log and excluded documents | `Invoke-MavenPython src/cplus06_extract.py` |
| C+06 scoring | Frozen v3 inputs and history described below | `Invoke-MavenPython src/cplus06_eval.py` |

C+02–04 also read the original C v2 contrast file and archived `extension_c_v2/predictions.csv`. Keep the C+04 module beside the other evaluators. A fresh prediction file may fail the historical digest checks. C+05 stopped after feasibility review without model scoring.

C+06 recruitment prints corpus-derived text. Keep that output local. C+06 scoring checks `cplus06_v3/validation_summary.json` against the original v1/v2 files, approved v3 inputs, raw and processed validation, model metadata and a separate review record. It needs archived summaries from C v2 and C+02–04. Preserve the exact v3 directory contents. Use only trusted local archives. C+07 and C+08 were retrospective review and consolidation stages with no model scoring.

## References

- [Li et al. (2024), MAVEN-FACT](https://aclanthology.org/2024.findings-emnlp.651/)
- [DeYoung et al. (2020), ERASER](https://aclanthology.org/2020.acl-main.408/)
- [RoBERTa-base model card](https://huggingface.co/FacebookAI/roberta-base)

## License

The original project code and accompanying documentation are available under the [MIT License](LICENSE). Datasets, pretrained models, third-party dependencies and private research records are outside this grant.
