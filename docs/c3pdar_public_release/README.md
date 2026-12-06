# C3P-dar public release project

Project record for preparing the public repository accompanying **C3P-dar:
Conditional Poisson Point Processes for Image-to-Radar Generation**.
Started 2026-11-23. These are development documents, not the final repository README.

- [Project plan](PLAN.md): phases, open decisions, and completion criteria.
- [Technical notes](TECHNICAL_NOTES.md): verified dependencies, patches, source
  locations, and reproducibility gaps.

## Purpose

Build a usable public research repository that:

1. Accompanies the article with understandable implementations and reproducible
   experiments.
2. Serves as a portfolio through clear code, documentation, and a working notebook.
3. Retains selected useful research tools, particularly the learning-rate range
   test, without importing the full history of abandoned experiments.

This is a separate project from the anonymous inspection-only package, which was
prepared but was not included in the CVPR submission. Its missing-assets scope is
not the target for the public release.

## Repository arrangement

The development repository may be a fork of Jonas' refactor and retain its history.
Preserve both his `main` and the `anonymous` branch. Use Jonas' refactoring as the
foundation, selectively incorporating fixes and naming improvements from the
anonymous branch and required functionality from the original RadarGen workspace.

Development is to take place under `LorenzHermannHuber`. The final public repository
will be a separate repository under that account, populated from a tested snapshot
with a fresh initial commit, without the development commit history. This was
agreed by the authors. Preserve applicable third-party notices and attribution.
Jonas and Tobias are to be invited to the final public repository; their account
names and access levels remain to be recorded.

The user's existing `fragenabhaken-ux` repositories are to be transferred to
`LorenzHermannHuber`, preserving their information. No transfers, new forks,
repository creation, or invitations have been performed in this project yet.

## Intended release

- The three paper predictors: RadarGen adaptation/C3P-dar loss reference,
  C3P-dar-Dv3 (compact DINO), and C3P-dar-RN50; retain the original RadarGen baseline.
- An introductory notebook showing camera frames, preprocessed conditioning,
  ground truth, predicted fields, and sampled radar points.
- Compatible trained checkpoints and a small example-data bundle, subject to
  redistribution terms; large assets should be downloadable separately from Git.
- A professional README, using RadarGen's README as a structural reference.
- Portable preprocessing, training, generation, evaluation, and corresponding
  instructions, with explicit limitations where reproduction is restricted.
- A supported LR range test using the same model/data/loss implementation.

The notebook should use package functions, execute top to bottom, show saved
outputs, and state hardware requirements. Preprocessed examples should avoid making
users run expensive preprocessing for their first prediction. Compact DINO on one
GPU is the proposed first target, not yet a confirmed requirement. CPU support and
the extent of multi-model comparisons remain open.

## Boundaries

Do not redistribute the privately supplied VoxelNeXt detector checkpoint:
redistribution permission has not been established. It must not block the basic
inference demonstration. Do not promise independent reproduction of downstream
detection scores without the necessary assets.

Retain the paper's sampling behavior for reproduction. Any improved within-cell
sampling must be an explicit separate option, with its effects evaluated. Additional
unused architectures are not a release requirement.

Keep documentation concise and technical. Add structure or tooling when it supports
a real user workflow, rather than expanding the repository for presentation alone.
