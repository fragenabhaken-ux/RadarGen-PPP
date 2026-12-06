# Public release plan

Status as of 2026-11-23: discovery and project documentation only. No public-release
working copy or destination repository has been created.

## 1. Preserve and organize the sources

- [x] Inventory local repository remotes and preprocessing dependency revisions.
- [x] Check preprocessing repositories for local changes and setup-time patches.
- [x] Record the agreed scope, repository arrangement, and technical findings.
- [ ] Transfer the three repositories owned by `fragenabhaken-ux` to
  `LorenzHermannHuber`; accept transfers and update local remotes.
- [ ] Establish the development fork/copy of Jonas' repository and confirm its
  visibility. Preserve `main`, `anonymous`, and history.
- [ ] Create an isolated development branch/working copy from Jonas' `main`.
- [ ] Select useful changes from `anonymous`; retain original conversion tools and
  stored results where they support validation or publication.

Completion: development and anonymous-review work are separate, sources are
preserved, and remotes/branches are documented. Avoid mixing unrelated local edits
into migration or release commits.

## 2. Establish a working inference baseline

- [ ] Select and test one dependency environment; reconcile the refactor's
  requirements with the original experimental environment.
- [ ] Restore necessary pinned upstream source and appropriate notices.
- [ ] Convert the compact DINO checkpoint to the refactored model format.
- [ ] Compare predictions, loss, and sampling with the original implementation on
  fixed examples, recording precision and tolerances.
- [ ] Add other paper models through the same interface and validate their distinct
  conversion/loading paths, especially the DiT/DC-AE encoder.
- [ ] Decide checkpoint hosting and publishable formats, configurations, revisions,
  checksums, and download instructions.

Completion: a documented command loads the intended trained model and produces
verified predictions without the original training environment or private paths.

## 3. Deliver the introductory notebook

- [ ] Confirm the initial hardware/model target with the user.
- [ ] Check redistribution terms for sample images, derived conditioning, radar
  targets, model weights, and the stored text embedding.
- [ ] Select a few complementary scenes and package their inputs and provenance.
- [ ] Implement camera/conditioning/target displays, field prediction, point-cloud
  sampling, and a small clearly labelled metric example.
- [ ] Explain repeat sampling and optional point budgets without implying that tiny
  examples reproduce full-validation scores.
- [ ] Run from a fresh kernel in the supported environment; retain compact outputs
  suitable for GitHub preview.

Completion: a reader can obtain assets and run a meaningful first prediction without
performing the full preprocessing pipeline. No private detector weights are needed.

## 4. Make experiment reproduction explicit

- [ ] Extract portable preprocessing from the original code, including the required
  scene-completion contract, without fixed Slurm layouts or machine paths.
- [ ] Pin model identities, source revisions, preprocessing settings, and input schema.
- [ ] Verify training configurations against the paper and actual training lineage;
  record global batch sizes, schedules, initialization, and resume behavior.
- [ ] Document generation, scoring, timing, and figure/table reproduction commands.
- [ ] Preserve relevant stored evaluations with neutral, portable provenance.
- [ ] Separate optional downstream detector dependencies and unavailable assets.
- [ ] Test a small preprocessing-to-loader path and appropriate short training and
  evaluation checks before claiming support for those workflows.

Completion: supported workflows have executable instructions; exact reproduction,
expected variation, and restricted experiments are distinguished honestly. A full
retraining run is not automatically required to verify every packaging change.

## 5. Retain selected research tools

- [ ] Port the LR range test into the refactored configuration/training interface.
- [ ] Remove fixed four-GPU/Slurm assumptions from its basic use.
- [ ] Provide one example configuration and an LR-versus-loss plot with a short
  explanation of interpretation and limitations.
- [ ] Decide individually whether other diagnostic tools justify maintenance.

Completion: the LR test is a usable method, not just an old config requiring an
unpublished training stack. Unused architectures remain deferred by default.

## 6. Publish a tested snapshot

- [ ] Finish the public README, paper/model mapping, attribution, citation, and
  applicable license/asset information. Do not invent an arXiv identifier.
- [ ] Review files for credentials, private paths, restricted assets, and excessive
  generated outputs; verify links and asset downloads.
- [ ] Tag the tested development snapshot and record the release source commit.
- [ ] Export the selected files, initialize the separate public repository with
  fresh history, and verify its exact contents.
- [ ] Publish under `LorenzHermannHuber`, invite Jonas and Tobias, and add the URL to
  the public article when ready.

Completion: the published snapshot corresponds to the tested source and notebook.
Keep subsequent public release history; do not repeatedly recreate the repository.

## Open decisions

- Development repository name, fork relationship, and visibility.
- Final public repository name and collaborator accounts/access.
- Initial notebook target: GPU/CPU, model selection, example count.
- Permitted example-data distribution and model/asset hosting location.
- Whether the public release launches with all three validated models or adds
  models incrementally; final reproduction claims must match delivered support.
