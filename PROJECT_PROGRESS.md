# UnlearnLab progress

## 01 · Isolated workspace and protocol

- Ran `git init -b dev UnlearnLab`, `git status -sb`, `git remote -v`, `lscpu`, `df -h .` and checked cgroup limits. Empty local dev, no remotes or inherited project instructions. No push attempted.
- Default Cloud Linux x86_64, Python 3.12.14, AMD EPYC 9V74, three visible logical CPUs with two CPUs of quota, 8 GiB cgroup RAM, 7.5 GiB available disk initially. No nvidia-smi. Local runtime is for validation only. Colab and Kaggle are external, no sign-in or GPU time used.
- HTTPS checks reached PyPI, PyTorch CPU index, Toronto CIFAR archive (200 after redirect) and arXiv metadata for all four cited papers. Started clean `python -m venv .venv` install. The host pip launcher had an invalid shebang, using python -m pip.
- Committed decision rules before any evaluation. Five-day scope prioritizes P0. Optional comparisons remain frozen until P0 fits a measured budget. No empirical claims.

## 02 · Data and requests

- Downloaded the public 170,498,071-byte CIFAR-10 archive to ignored data/, checked MD5 c58f30108f718f92721af3b95e74349a and locked SHA-256 in the loader. No model training. Synthetic label check with PYTHONPATH=src returned [2250, 2250, 1, 10, 100] for primary, development and probes.
- Added deterministic split and manifest code plus seven data tests. Clean installation and official-data verification running separately.
