# Streamlit deployment

The app reads saved evidence. The application environment uses `requirements.txt` without PyTorch, CUDA or access to Drive. Run `python -m streamlit run app.py` from the repository root. The app opens the validated full CIFAR-10 results by default. The separate smoke profile is labeled as synthetic. To review another import locally set `UNLEARN_RESULTS` to the directory containing its profile subdirectories.

## Owner-managed Community Cloud steps

1. Check that [Aditya-1912/UnLearn-Lab on dev](https://github.com/Aditya-1912/UnLearn-Lab/tree/dev) includes the accepted results, their provenance, the theme and `app.py`. Review the content that viewers will see.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and connect GitHub. For a private repository, authorize access through your account or organization and check the free plan's private-app limits.
3. Choose **Create app**, select the repository, choose **dev** and set the entrypoint to `app.py`. Under advanced settings choose Python 3.12 if available. No project secrets or GitHub tokens belong in source.
4. Review the app visibility and viewer list before deploying. Repository access and dashboard access are separate settings. The owner controls publication.
5. After launch, check the profile, run IDs, all six views and audit download against the accepted report. If files are missing the app displays an unavailable state. Review any automatic rebuild triggered by future commits to the chosen branch.

Local testing is recorded in [the final audit](FINAL_AUDIT.md). No hosted deployment is claimed.
