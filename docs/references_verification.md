# References Verification Log

Verification date: `2027-01-01`. Every entry below was checked directly against its primary source (arXiv API `export.arxiv.org`, USENIX proceedings page, NDSS proceedings page, or official Indian government portals). Only entries marked **VERIFIED** appear on the poster and in `docs/references.bib`.

| # | Citation Key | Candidate | Status | Primary URL Opened |
|---|---|---|---|---|
| 1 | `wu2025promptleakage` | Wu et al., *I Know What You Asked*, NDSS 2025 | **VERIFIED** | https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/ |
| 2 | `sorensen2024leftoverlocals` | Sorensen & Khlaaf, *LeftoverLocals*, arXiv:2401.16603 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=2401.16603 |
| 3 | `carlini2019secretsharer` | Carlini et al., *The Secret Sharer*, USENIX Security 2019 | **VERIFIED** | https://www.usenix.org/conference/usenixsecurity19/presentation/carlini |
| 4 | `kwon2023pagedattention` | Kwon et al., *PagedAttention / vLLM*, SOSP 2023, arXiv:2309.06180 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=2309.06180 |
| 5 | `qwen2024qwen25` | Qwen Team, *Qwen2.5 Technical Report*, arXiv:2412.15115 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=2412.15115 |
| 6 | `su2021roformer` | Su et al., *RoFormer*, arXiv:2104.09864 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=2104.09864 |
| 7 | `merity2016pointer` | Merity et al., *Pointer Sentinel Mixture Models*, arXiv:1609.07843 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=1609.07843 |
| 8 | `dettmers2023qlora` | Dettmers et al., *QLoRA*, arXiv:2305.14314 | **VERIFIED** | https://export.arxiv.org/api/query?id_list=2305.14314 |
| — | `india2023dpdp` | Digital Personal Data Protection Act, 2023 (India) | **UNVERIFIED** (excluded) | https://www.meity.gov.in/writereaddata/files/Digital%20Personal%20Data%20Protection%20Act%202023.pdf (HTTP 404); https://www.indiacode.nic.in/handle/123456789/22037 (JS shell only, no readable Act text) |

---

## Detailed Verification Notes

1. **`wu2025promptleakage` — VERIFIED**
   - **Title:** *I Know What You Asked: Prompt Leakage via KV-Cache Sharing in Multi-Tenant LLM Serving*
   - **Authors:** Guanlong Wu, Zheng Zhang, Yao Zhang, Weili Wang, Jianyu Niu, Ye Wu, Yinqian Zhang
   - **Venue / Year:** NDSS Symposium 2025
   - **Supporting content:** Abstract on NDSS proceedings page confirms prompt leakage via KV-cache sharing across tenants in multi-tenant LLM serving (`PROMPTPEEK`).

2. **`sorensen2024leftoverlocals` — VERIFIED** *(author spelling corrected from prompt candidate `"Khlaim"` to **`Khlaaf`**)*
   - **Title:** *LeftoverLocals: Listening to LLM Responses Through Leaked GPU Local Memory*
   - **Authors:** Tyler Sorensen, Heidy Khlaaf
   - **Venue / Year / ID:** arXiv preprint `arXiv:2401.16603v1`, published `2024-01-29`
   - **Supporting content:** Abstract confirms cross-process recovery of leftover GPU local memory on Apple, Qualcomm, and AMD GPUs, specifically impacting LLMs.

3. **`qwen2024qwen25` — VERIFIED**
   - **Title:** *Qwen2.5 Technical Report*
   - **Authors:** Qwen Team (An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, et al.; 44 authors listed)
   - **Venue / Year / ID:** arXiv preprint `arXiv:2412.15115v2`, published `2024-12-19`
   - **Supporting content:** Introduces the Qwen2.5 series of LLMs used in our FP16 1.5B and NF4 3B evaluations.

4. **`kwon2023pagedattention` — VERIFIED**
   - **Title:** *Efficient Memory Management for Large Language Model Serving with PagedAttention*
   - **Authors:** Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica
   - **Venue / Year / ID:** SOSP 2023; `arXiv:2309.06180v1`, published `2023-09-12`
   - **Supporting content:** Abstract establishes KV-cache memory management and serving reuse in LLM inference.

5. **`su2021roformer` — VERIFIED**
   - **Title:** *RoFormer: Enhanced Transformer with Rotary Position Embedding*
   - **Authors:** Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu
   - **Venue / Year / ID:** `arXiv:2104.09864v5`, published `2021-04-20`
   - **Supporting content:** Abstract introduces Rotary Position Embedding (RoPE) used for post-RoPE absolute position IDs in the KV arena.

6. **`carlini2019secretsharer` — VERIFIED**
   - **Title:** *The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks*
   - **Authors:** Nicholas Carlini, Chang Liu, Úlfar Erlingsson, Jernej Kos, Dawn Song
   - **Venue / Year / Pages:** 28th USENIX Security Symposium (USENIX Security 19), 2019, pp. 267–284, ISBN `978-1-939133-06-9`
   - **Supporting content:** USENIX proceedings metadata and presentation page confirm canary-insertion methodology for testing memorisation/exposure.

7. **`merity2016pointer` — VERIFIED**
   - **Title:** *Pointer Sentinel Mixture Models*
   - **Authors:** Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher
   - **Venue / Year / ID:** `arXiv:1609.07843v1`, published `2016-09-26`
   - **Supporting content:** Originating paper for the WikiText-2 benchmark used for perplexity evaluation.

8. **`dettmers2023qlora` — VERIFIED**
   - **Title:** *QLoRA: Efficient Finetuning of Quantized LLMs*
   - **Authors:** Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer
   - **Venue / Year / ID:** `arXiv:2305.14314v1`, published `2023-05-23` (comment: Extended NeurIPS submission)
   - **Supporting content:** Introduces 4-bit NormalFloat (NF4) quantization used for the secondary `Qwen2.5-3B-Instruct` validation.

9. **`india2023dpdp` — UNVERIFIED (excluded from poster & BibTeX)**
   - **Reason:** Primary MeitY PDF URL returned `HTTP 404 Not Found`; India Code handle returned a minimal JavaScript portal shell without readable Act text. Per strict verification policy, omitted from the poster's numbered References list until an accessible official gazette PDF is archived/verified.

## Prior Work Search Summary (KV-Cache Erasure, Sanitisation & Unlearning)

Web search identified active concurrent work in KV-cache privacy and context erasure (we make **no** "first" or "novel" claims on the poster):
- *I Know What You Asked* / `PROMPTPEEK` (Wu et al., NDSS 2025) — cross-tenant prompt leakage via KV-cache prefix sharing.
- *Shadow in the Cache* / `KV-Cloak` (Luo et al.) — reconstruction attacks on KV-cache and reversible matrix obfuscation.
- *SafeKV* — selective KV-cache sharing with radix-tree isolation to mitigate timing side channels.
- *CachePrune* — token-level dynamic masking/scrubbing of sensitive segments in shared KV caches.
- *KVEraser* (Li et al.) — learned steering states (LoRA) for localized context erasing inside KV caches without full recomputation.
