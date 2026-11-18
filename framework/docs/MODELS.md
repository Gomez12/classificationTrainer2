# Permitted model inventory

The manually maintained allowlist controls membership. The revisions below record the publisher metadata retrieved at bootstrap. A run pins the revision it actually uses. The inventory does not authorize new models.

| Family member | Observed revision | Modalities | Technical requirements |
| --- | --- | --- | --- |
| LFM3-Omni-2B | `21d75123f86c1f7ffb4bef1ea202710c4e7ebe67` | Text, vision and audio input, text and audio output | Multimodal processor and modality-specific runtime |
| LFM3-VL-2B | `23387beda43c60310348e83e25f78f33c3140d3a` | Text, image and video input, text output | Vision processor and compatible generation backend |
| LFM3-1.7B-Base | `7bca5038823c0d0f14efe06439109354a10e014c` | Text completion | Tri-hybrid LFM3 implementation and matching tokenizer |
| LFM3-1.7B | `1da06bec6a819da10b54c67e5c90972b46d81871` | Text chat | Tri-hybrid LFM3 implementation and matching tokenizer and chat template |
| LFM3-Audio-2B | `2d6c1f99c129b3ef07a8d168bc0ff08e2bdb93f1` | Text and audio input and output | Audio processor, codec and compatible generation backend |

Publisher metadata reports LFM Open License v1.0 for these models. Consult the license and runtime requirements at the revision in use. Generation backends and modality processors must be selected per experiment. [LiquidAI LFM3 model family](https://huggingface.co/blog/LiquidAI/lfm3)
