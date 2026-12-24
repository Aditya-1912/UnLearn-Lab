# UnlearnLab downloads

For a working copy, download **[UnlearnLab-Project.zip](UnlearnLab-Project.zip)** and extract it. Open the included README and follow the environment setup. You can explore the saved results on a CPU without downloading CIFAR-10.

On any GitHub ZIP page, choose **Download raw file**. The first three packages below contain unchanged files from [revision d23f6f0](https://github.com/Aditya-1912/UnLearn-Lab/tree/d23f6f062544ac945bc22cd18f7574b0db25827d), before the download library was added. For later changes and all files together, use **Code → Download ZIP** on [dev](https://github.com/Aditya-1912/UnLearn-Lab/tree/dev).

| File | Contents |
|---|---|
| [Project ZIP](UnlearnLab-Project.zip) | 77 files including the source, Streamlit app, configurations, dependencies, tests, notebooks, figures and reports |
| [Results ZIP](UnlearnLab-Results.zip) | All 16 files under [results](../results/). Use `full/` for the study and `smoke/` for the synthetic software check |
| [Study pack](UnlearnLab-Study-Pack.zip) | Start with [the PDF](../output/pdf/UnlearnLab-Study.pdf), [report](../docs/REPORT.md), [18 interview questions and pitches](../docs/INTERVIEW.md) or [résumé bullets](../results/full/CLAIMS.md). The pack also contains the supporting tables, notebooks, charts and documentation |
| [Original Colab export](UnlearnLab-full-deb03603b721.zip) · [checksum](UnlearnLab-full-deb03603b721.sha256) | CIFAR-10, SmallCNN, three Tesla T4 seeds, 21 model records and nine timing probes. This is the exact ZIP received from Colab |
| [Accepted CPU export](UnlearnLab-smoke-f254fe1f4519.zip) · [checksum](UnlearnLab-smoke-f254fe1f4519.sha256) | Synthetic seed 0 for software validation. Its digest matches [smoke provenance](../results/smoke/provenance.json) |

The [executed notebook](../notebooks/UnlearnLab_Smoke_Executed.ipynb) shows a separate CPU test of the notebook workflow. Its temporary output paths are illustrative. Only the [full run](../results/full/AUDIT.md) supports the CIFAR-10 conclusions. Neither privacy control met the threshold for a positive privacy finding.

## Integrity and recovery

From the download directory, run `sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on macOS. The [checksum list](SHA256SUMS) covers five ZIPs and two original checksum files. On Windows, compare `Get-FileHash .\UnlearnLab-Project.zip -Algorithm SHA256` with the corresponding entry.

The [original private release](https://github.com/Aditya-1912/UnLearn-Lab/releases/tag/backup-297965fa) preserves [UnlearnLab-Backup.zip](https://github.com/Aditya-1912/UnLearn-Lab/blob/backup-297965fa/UnlearnLab-Backup.zip) with the first 16 commits, plus the T4 ZIP and checksum. Its **Source code (zip)** includes all three. For the current history, see [offline recovery](../RESUME_TASK.md#offline-recovery).

The accepted exports include run identifiers, configuration, split IDs, aggregate metrics and a stage journal. Keep these files private. Neither export contains model weights or the CIFAR-10 image files. Resuming a training job requires the original checkpoint directories. Older development exports with other source digests are excluded from this collection.
