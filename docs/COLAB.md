# Run, recover and import

## Free Colab workflow

1. Download `notebooks/UnlearnLab_Complete.ipynb`. Open [Colab](https://colab.research.google.com/), select **File → Upload notebook**, and select the file. A private clone is unnecessary.
2. Choose **Runtime → Change runtime type**, select a free GPU such as T4 and save. Avoid paid compute. Keep **full** selected in the first code cell. **Quick** is a short SmallCNN development run. **Smoke** uses a tiny linear network on synthetic inputs.
3. Choose **Runtime → Run all**. Authorize the notebook's Drive prompt. The project writes only under `MyDrive/UnlearnLab/` on Drive. The cache and extracted code stay under `/content`. Runtime dependencies are installed for training subprocesses. The installed PyTorch and torchvision CUDA pair is preserved.
4. Check the final status and profile. A CPU or failed budget gate leaves P0 blocked. A completed smoke table confirms the software path only. A scientific disagreement is recorded separately from execution failure.
5. For **full**, retrieve both files printed by the last cell, typically `MyDrive/UnlearnLab/runs/full/<identity>/exports/UnlearnLab-full-<id>.zip` and the adjacent `.sha256`. The archive includes the manifest, evidence, logs, budget, plan, CSV tables, report and figures. Preserve the private checkpoint directories separately if recovery is needed. Default exports exclude them.

## Recovery

Run the same notebook again with the same profile, Drive folder and GPU model. Use one writer. The run identity binds the source bundle, configuration, runtime versions and hardware. Changing these can create a new run directory. Review available space before starting another identity. A GPU allocation is never guaranteed.

- `runs/<profile>/<identity>/runs.jsonl` records sanitized stage events including IDs and exit status. A RUNNING event without its terminal event can indicate disconnection. Retain failed attempts.
- `data.json` and `config.json` freeze split identities and configured settings. `budget.json` records full pilot measurements. `resolved.json` and its seal freeze the chosen architecture, recipe and trial log before evaluation.
- `seedN/pre` holds unchanged controls and pinned SISA boundaries. `seedN/post` holds request-specific outputs. Keep optimizer, scheduler, sampler and RNG states together. Epoch-level recovery can repeat an interrupted epoch. Costs describe committed work and exclude downtime and discarded partial attempts.
- `seedN/*.done` points to a checksummed result. The runner can reuse verified stages and rebuild a damaged boundary from an earlier valid state. For a corrupted immutable recipe, manifest or completed record, preserve the directory and restore a known-good backup or use an empty output root. Do not edit a completed run into compliance.
- A pilot OOM marks that candidate infeasible. A failure after freezing stops the job. Keep the batch and recipe fixed when retrying. If runtime or batch must change, start a new study identity and document the departure.

## Kaggle fallback

Import the same notebook privately on Kaggle, choose a free GPU and enable internet for package installation. If available, attach the official `cifar-10-python.tar.gz` under `/kaggle/input`. The notebook copies it to a writable local cache, checks the same SHA-256 and stores outputs in `/kaggle/working/UnlearnLab`. Use **Save Version** with outputs retained privately. Reattach those outputs as a private input with `<dataset>/UnlearnLab/runs` to restore an empty working directory. Check free disk and GPU quota before resuming. Hardware changes create separate identities.

## Validate on return

Save the ZIP and checksum together. From the same source checkout, activate the development environment and run the following command with the printed filename.

```bash
python scripts/ingest_results.py /path/to/UnlearnLab-full-<id>.zip
```

Replace the example path including angle brackets. Alternatively pass `--sha256` with the printed digest. The importer checks the external checksum, exact file set, bounded sizes, internal digests, current source, frozen identifiers, references, calibrated scores, trial choices, seed coverage, arithmetic and run records. Checksums detect changes. They do not authenticate a sender. Only use your own exports.

Accepted files appear under `results/<profile>/`. Tables, figures, the audit and dashboard input are regenerated. Full imports also write `CLAIMS.md` and refresh the marked README section. The repository already contains the verified full study. A conflicting duplicate fails. To inspect a second run without overwriting the first use `--dest runs/review` and point `UNLEARN_RESULTS` there when launching Streamlit. The checked-in full snapshot uses lossless `evidence.json.gz` with a SHA-256 over its uncompressed bytes. Alternate review directories retain plain JSON. Run `python scripts/verify_study.py --archive "$FULL_ARCHIVE"` to compare the signed-off snapshot against the original export and official data. Restart the app after import. Review and commit only sanitized results. The two [archived exports](../downloads/README.md) have been individually reviewed and verified against their provenance. Keep new exports local until reviewed. Keep credentials, raw logs, checkpoint directories and dataset files out of Git.

## Rebuild the notebook

After changing a study module, commit the reviewed sources, run `python scripts/build_notebook.py`, then `python scripts/build_notebook.py --check` and `python scripts/check_notebook.py`. Changes alter the source identity. Keep the old commit to import its matching results. The CPU execution test uses an isolated directory and writes a local executed copy under `runs/`.
