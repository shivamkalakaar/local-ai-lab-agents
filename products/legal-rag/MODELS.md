# Models

Legal RAG uses four neural models and one statistical sentence segmenter. The project rule is that each model, and
the checkpoint it was built from, comes from an organization in the United States or the European Union and is
released under a license that allows commercial use. Table 1 records each model as identified on its model card
on 2026-12-11. Revisions are Hugging Face commit identifiers; the code loads exactly these revisions
(`legal_rag/models.py`), and the generator file is identified by its SHA-256 digest.

Table 1. Models, licenses and base checkpoints.

| Role | Model | Organization (country) | License | Base checkpoint | Pinned revision |
|---|---|---|---|---|---|
| Generator and document summaries | Gemma 4 31B-it, file `gemma-4-31B-it-Q8_0.gguf` from `unsloth/gemma-4-31B-it-GGUF` | Google (United States); the model card names Google DeepMind as author. GGUF conversion by Unsloth (country not stated on the model card) | Apache 2.0 (card links the Gemma 4 license page) | `google/gemma-4-31B-it`, itself fine-tuned from `google/gemma-4-31B` (Apache 2.0) | GGUF SHA-256 `d5808e5874e660a85ab45b2da00c9e3b4a003621249a333772232d1a703e4d67`, present at `unsloth/gemma-4-31B-it-GGUF` revision `c1ac76e99d5513b141e8adde7288b85c3f9c32ec` |
| Passage and query embeddings | `google/embeddinggemma-300m` | Google (United States); the model card names Google DeepMind as author | Gemma Terms of Use (gated download) | Gemma 3 with T5Gemma initialization (model card) | `57c266a740f537b4dc058e1b0cda161fd15afa75` |
| Optional reranker (off by default) | `ibm-granite/granite-embedding-reranker-english-r2` | IBM (United States) | Apache 2.0 | `ibm-granite/granite-embedding-english-r2` (IBM, Apache 2.0; its card names no further base) | `d09d3d6971b689bf9c23839e45a470874d46e13a` |
| Support check | `lytang/MiniCheck-Flan-T5-Large` | The University of Texas at Austin and Salesforce AI Research (United States) | MIT | `google/flan-t5-large` (Google, Apache 2.0) | `96eafd01cee2d16cf81aaa2fb226b14f422a37b3` |
| Sentence segmentation (not neural) | NUPunkt 0.8.0 | ALEA Institute (United States) | MIT | None | Version fixed by `uv.lock` |

## Notes

1. **Generator.** The FarmShare jobs check the GGUF file against the SHA-256 digest above before starting
   llama.cpp (`farmshare/common.sh`). The earlier studies of document question answering and legal evidence retrieval used a file of the same name from the same
   repository; their run records name the file but not its digest. On 2026-12-11 the file at the listed revision
   had this digest. The revision of `google/gemma-4-31B-it` from which Unsloth converted
   the file is not recorded in the GGUF repository metadata that we checked. The card of the GGUF repository lists
   Apache 2.0 and `google/gemma-4-31B-it` as its base model.
2. **EmbeddingGemma.** The Hugging Face card is gated, so the license was read from the repository metadata
   (`license: gemma`) and the base checkpoint from Google's model card. The Gemma Terms of Use (last modified
   2026-04-01) grant the right to use, reproduce, modify and distribute the model, subject to the Gemma Prohibited
   Use Policy and to distribution conditions. They contain no non-commercial restriction. They are not an
   open-source license.
3. **MiniCheck.** The weights are released under MIT. The MiniCheck paper (Tang, Laban and Durrett, EMNLP 2024,
   arXiv:2404.10774) states that part of the training data was synthesized with GPT-4. We do not use any model
   output as data ourselves; the provenance of this checkpoint's training data is recorded here for review.
4. **Reranker.** The reranker is used only if it improves retrieval over no reranking on the dev split.

## References

Tang, L., Laban, P., and Durrett, G. (2024). MiniCheck: Efficient fact-checking of LLMs on grounding documents.
In Proceedings of EMNLP 2024. https://arxiv.org/abs/2404.10774
