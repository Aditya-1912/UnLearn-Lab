# UnlearnLab dashboard

These screenshots show the local Streamlit app reading the verified [CIFAR-10 study](../../results/full/AUDIT.md). The seed selector is set to 1. Summary panels combine all three seeds where indicated. Open any image for the full view.

| Deletion audit | Deletion request |
|---|---|
| [![Summary of the three seeds and method costs](home.png)](home.png) | [![The primary deletion reaches all five first slices](request.png)](request.png) |
| **Method comparison** | **Membership inference audit** |
| [![Replay against the original and fresh ensembles](comparison.png)](comparison.png) | [![ROC curves and the weak control check](membership.png)](membership.png) |
| **Experiments** | **About** |
| [![Run identifiers and resource use](experiments.png)](experiments.png) | [![References and limits of the study](about.png)](about.png) |

The [research report](../REPORT.md) explains why exact replay agreement leaves the privacy question open. Use the [local setup](../../README.md#explore-the-saved-study) to change methods, seeds or membership scores.
