# Development baseline review

The initial source profile sampled ten files in XLSX, text, XML, zipped text/XML and PDF. The archives contain Dutch, English and French terminology, plus mixed metadata. The sampled prefixes did not establish German domain coverage. The raw profiles are task-local. The supervised data use Teacher-authored passages based on sampled domains.

The LFM3-1.7B baseline ran on CUDA on 48 requests derived from four held-out development groups, with all 12 directions. It matched no reference verbatim after normalization and preserved all critical tokens on 25 requests. Mean character similarity was 0.3905. The worst visible failures are response-format violations and literal technical terms. For example, it generated an analysis and translated the French electrical term “presse-étoupe” as “pressure cooker.” Several German-target responses simply echoed the request.

Decision: fit one rank-8 LoRA on 168 supervised translation requests from 14 independent groups, then run the same development panel with identical prompts and decoding. The hypothesis is that target-only supervised completion will reduce request echoing and improve domain translation. The first baseline attempt failed due to a Python standard-library module name collision. Renaming the task profiling tool resolved it.
