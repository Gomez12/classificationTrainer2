# Source-scale Teacher session

The two-hour session compared research candidates against the pinned experimental release `v0.4.44-verified-tool-function-rc.1`. The task definition and central model allowlist retained their start fingerprints. The four official workbooks had different file hashes and reproduced the same normalized EZ-base catalog.

## Recorded session

- Start inventory, authorization, original source profile and workbook fingerprints are in `teacher-scale-20261122-start.json`.
- Personal reviews, bounded run measurements and the release decision are in `../evaluations/teacher-scale-20261122.json`. The corresponding executable parameter sets are in `../configs/`.
- Exact prior tool variants are archived under `../snapshots/teacher-scale-20261122/`. Restore the specified implementation hashes and input fingerprints before claiming a replay.
- The new native comparison is in `../evaluations/teacher-scale-20261122-native-development.json`. Its eight source review manifests are under `../candidates/native/` with the prefix `scale-v2-native-source-`.

## Source groups and model artifacts

- The three timestamped pool manifests under `../../datasets/source-pools/` identify the private group draws and store checksums. The normalization archives retain original locators. There are 300,000 unreviewed candidate training groups and 30,000 reserved groups. The independently reviewed 107 groups are contained only in the reserve. No real supplier annotation was used as a supervised target.
- The source-shaped v2 datasets retain 1,450 synthetic training groups, the 1,441-record shortlist-audited subset and 104 development plus 128 confirmation groups in separate files. They use official catalog descriptions and aggregate supplier formats. The frozen data bytes are versioned and the private raw inputs remain local.
- The interrupted fit performed 207 optimizer updates and retained step 204. The audited fit performed 332 optimizer updates and retained steps 150 and 332, with exact weights and optimizer states under `../artifacts/scale-v2-*-lora-step-*/`.
- To restore a retained checkpoint, copy the files listed in its manifest from the versioned archive back to the manifest's local `path`. Verify each SHA-256 before loading. The archived training progress, model license and sealed model revision document the exact fit. The newer native reviews extend the protected family inventory, so replay the fit from the exact dataset state recorded before those reviews were registered.
- Native inference replay needs the original DirtyInput files or the sealed local snapshots identified by the manifests. The Git repository contains metadata and synthetic rows. Private product descriptions and group pools are held under `.artifacts`.

## Release decision

The recommended experimental release remains `v0.4.44-verified-tool-function-rc.1`. No stable promotion was justified. Retain the learned checkpoints and experimental shortlist code for further comparison. Keep the remaining reserved groups independent of training and evaluate product-role support and order-independent selection before reopening promotion.
