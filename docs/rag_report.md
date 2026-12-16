# Part D RAG Policy Retrieval & Grounding Report

**Commands run:** `.\.venv\Scripts\python.exe -m src.rag` and `.\.venv\Scripts\python.exe -m src.llm`  
**Encoder & Store:** CPU `all-MiniLM-L6-v2` (`384` dimensions), persisted to `data/processed/policy_chunks.jsonl`.

---

## 1. Chunking Comparison (`src/rag.py`)

- **Section chunker:** **12** chunks (`P01` through `P12`), preserving each policy heading, ID, and complete rule body.
- **Fixed-size chunker (`200` characters):** **15** contiguous chunks (`F01` through `F15`).

### Three Real Fixed-Size Chunks Cut Mid-Word or Mid-Sentence

| Chunk ID | Span | Overlaps | Exact Chunk Text | Impact on Meaning |
| --- | --- | --- | --- | --- |
| `F02` | `200:400` | `P01, P02` | `' more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'` | Starts mid-sentence (losing the `60 minutes` condition from `P01`) and slices `"payment"` into `"paym"`, blending two unrelated policies into one embedding. |
| `F03` | `400:600` | `P02` | `'ent method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was pl'` | Begins with the severed suffix `"ent method."` (`payment` split) and ends on `"pl"` (`placed` split), stripping the `## P02 - Refund Timelines` heading context. |
| `F04` | `600:800` | `P02, P03` | `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will either refund the value of the affected item or arrange a replacement delivery'` | Starts with `"aced."` from `P02` and ends mid-sentence before `", whichever the customer prefers."`, splitting `P03`'s resolution condition across chunk boundaries. |

---

## 2. Embeddings & Cosine Similarity Verification

- Both chunk sets were embedded into `384`-column matrices using `all-MiniLM-L6-v2` (`(12, 384)` for sections, `(15, 384)` for fixed chunks).
- `cosine_sim(a, b)` (dot product divided by vector L2 norms, returning `0.0` when either norm is zero) was verified against `sklearn.metrics.pairwise.cosine_similarity` across **24** vector pairs: **largest absolute difference = `2.776e-16`** (well within `1e-6`).

---

## 3. Retrieval Evaluation on the 12 Labelled Questions

### Hit@1 and Hit@3 Summary (`N = 12`)

| Retrieval Method | Hit@1 (Count / %) | Hit@3 (Count / %) |
| --- | ---: | ---: |
| Section Embeddings (`P01`–`P12`) | **10 / 12 (83.33%)** | **11 / 12 (91.67%)** |
| Fixed-Size Embeddings (`200` chars, overlap credit) | **10 / 12 (83.33%)** | **11 / 12 (91.67%)** |
| Keyword Baseline (lowercased, stop words removed) | **5 / 12 (41.67%)** | **8 / 12 (66.67%)** |

### Per-Question Top-1 Results

| # | Question | Expected | Section Top-1 (Score) | Fixed-Size Top-1 (Overlap, Score) | Keyword Top-1 (Overlap Count) |
| ---: | --- | --- | --- | --- | --- |
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` (`0.4460`) | `F05` (`P03,P04`, `0.4105`) | `P04` (`2`) |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` (`0.5340`) | `F03` (`P02`, `0.4818`) | `P05` (`1`) |
| 3 | They forgot to include my raita | `P03` | `P03` (`0.3080`) | `F04` (`P02,P03`, `0.2740`) | `P01` (`0`) |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` (`0.2763`) | `F05` (`P03,P04`, `0.2488`) | `P04` (`1`) |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` (`0.5190`) | `F06` (`P04,P05`, `0.4708`) | `P02` (`2`) |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` (`0.5507`) | `F08` (`P06,P07`, `0.4994`) | `P01` (`1`) |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` (`0.4088`) | `F09` (`P07`, `0.4781`) | `P07` (`3`) |
| 8 | Can I use two coupons together? | `P08` | `P08` (`0.4246`) | `F10` (`P07,P08`, `0.3796`) | `P01` (`0`) |
| 9 | I got a new SIM and need to update my registered number | `P09` | `P09` (`0.4905`) | `F11` (`P08,P09`, `0.3646`) | `P09` (`2`) |
| 10 | The app freezes whenever I open the cart | `P10` | `P10` (`0.5306`) | `F13` (`P10,P11`, `0.4110`) | `P10` (`1`) |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` (`0.6623`) | `F08` (`P06,P07`, `0.4840`) | `P11` (`4`) |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` (`0.3322`) | `F15` (`P12`, `0.3044`) | `P02` (`1`) |

### Keyword Failures Solved by Semantic Retrieval (Vocabulary Gaps)

- **Q02 (`P02`):** `"money back in my bank account"` vs `"refund timelines"` / `"2 to 3 business days"` (`P05` matched `"money"` instead).
- **Q03 (`P03`):** `"forgot to include"` vs `"missing or incorrect item"` (`0` shared content words with `P03`).
- **Q05 (`P05`):** `"did not go through"` vs `"not confirmed"` (`P02` matched `"UPI"` and `"order"` instead).
- **Q06 (`P06`):** `"3000 rupee"` / `"pay by cash"` vs `"2000 INR"` / `"Cash on Delivery"` (`0` distinct keyword advantage over `P01`).
- **Q08 (`P08`):** `"two coupons together"` vs `"one promo code"` / `"not combinable"` (`0` shared words with `P08`).

### Semantic Retrieval Failures

- **Section Embeddings — Q01 (`P01` expected, `P04` top-1 at `0.4460`, `P01` rank-2 at `0.3702`):** `"food"` and `"after an hour"` aligned closer to `P04` (`"food"` + `"within 1 hour of delivery"`) than `P01`, which states `"30 minutes"` and `"60 minutes"` rather than `"hour"`.
- **Section Embeddings — Q12 (`P12` expected, `P03` top-1 at `0.3322`, `P12` outside top-3):** Conversational phrasing (`"three days"`, `"issue"`, `"who do I talk to"`) lacked surface overlap with `P12`'s formal terms (`"48 hours"`, `"escalated"`, `"senior care executive"`).
- **Fixed-Size Embeddings — Q11 (`P11` expected, `F08` top-1 overlapping `P06, P07` at `0.4840`):** `F08` contains intact wording about Cash on Delivery, `"orders up to 2000 INR"`, and `"paid online"`, whereas `P11`'s Gold free-delivery sentence is split across `F13` (ending `"Gold members get free delive"`) and `F14` (starting `"ry on orders above 199 INR"`), diluting `P11`'s delivery-fee signal below `F08`.

---

## 4. Prompt Design, `MIN_SCORE`, and Hallucination Check (`src/llm.py`)

- `prompts/system_prompt.md` stores the static `Goal`, `Constraint`, `Format`, and two worked `Example`s (one `[P01]` citation, one `No policy found for this question.` refusal). `build_prompt(query, chunks, history)` serializes the `### Context` section as structured JSON (`{"status": "SUFFICIENT"|"INSUFFICIENT", "chunks": [{"tag": ..., "text": ...}]}`) so `mock_llm(prompt)` parses only that JSON payload, remains immune to status or delimiter text inside recalled chunks, answers from the first chunk alone, and enforces `< 80` words including the trailing citation tag.
- **Chosen `MIN_SCORE` = `0.2072`:** Midpoint between the highest out-of-scope top-1 cosine score (`0.1381` for `"Recommend a good laptop under 60000 rupees"`) and the lowest in-scope top-1 score (`0.2763` for `Q04`).

### 15-Query Grounding & Refusal Results (`MIN_SCORE = 0.2072`)

| Scope | # | Query | Expected | Top-1 ID | Top-1 Score | Answer Cited / Refused |
| --- | ---: | --- | --- | --- | ---: | --- |
| In-Scope | 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` | 0.4460 | Cited `[P04]` (wrong section retrieved) |
| In-Scope | 2 | How long until the money is back in my bank account after cancelling? | `P02` | `P02` | 0.5340 | Cited `[P02]` |
| In-Scope | 3 | They forgot to include my raita | `P03` | `P03` | 0.3080 | Cited `[P03]` |
| In-Scope | 4 | The biryani was stone cold and soggy when it arrived | `P04` | `P04` | 0.2763 | Cited `[P04]` |
| In-Scope | 5 | Amount debited from my UPI but the order did not go through | `P05` | `P05` | 0.5190 | Cited `[P05]` |
| In-Scope | 6 | Can I pay by cash for a 3000 rupee order? | `P06` | `P06` | 0.5507 | Cited `[P06]` |
| In-Scope | 7 | I changed my mind right after placing the order, any charge? | `P07` | `P07` | 0.4088 | Cited `[P07]` |
| In-Scope | 8 | Can I use two coupons together? | `P08` | `P08` | 0.4246 | Cited `[P08]` |
| In-Scope | 9 | I got a new SIM and need to update my registered number | `P09` | `P09` | 0.4905 | Cited `[P09]` |
| In-Scope | 10 | The app freezes whenever I open the cart | `P10` | `P10` | 0.5306 | Cited `[P10]` |
| In-Scope | 11 | Do Gold members pay delivery fee on small orders? | `P11` | `P11` | 0.6623 | Cited `[P11]` |
| In-Scope | 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` | 0.3322 | Cited `[P03]` (wrong section retrieved) |
| Out-of-Scope | 1 | What is the capital of Australia? | Refuse | `P11` | 0.0207 | `No policy found for this question.` |
| Out-of-Scope | 2 | Recommend a good laptop under 60000 rupees | Refuse | `P10` | 0.1381 | `No policy found for this question.` |
| Out-of-Scope | 3 | How do I invest in mutual funds? | Refuse | `P02` | 0.0462 | `No policy found for this question.` |

- **Summary:** `10 / 12` in-scope questions cite the exact expected policy ID (`Q01` and `Q12` are retrieval mismatches rather than threshold refusals), **`0 / 12` in-scope questions are wrongly refused** by `MIN_SCORE = 0.2072`, and **`3 / 3` out-of-scope questions are refused** with `No policy found for this question.`

---

## 5. RAG vs. Fine-Tuning

Retrieval (RAG) is a far better fit than fine-tuning for `policies.md` because care rules and compensation limits change frequently.
If operations changes `P01`'s 30-minute and 60-minute delay thresholds or updates the 2,000 INR Cash-on-Delivery cap, we simply edit the handbook text and re-run `python -m src.rag` in seconds.
Fine-tuning model weights on every policy revision would be slow, expensive, and prone to memorizing stale numbers that cannot be audited cleanly per section.
RAG also enforces explicit `[P01]`–`[P12]` citations at answer time, making compliance verification immediate for care agents.
By contrast, a trained supervised model is much better for **Part B's refund-risk prediction** (`XGBClassifier` on tabular delivery and customer signals).
Predicting numeric refund probability requires learning nonlinear feature interactions across `delay_min`, `restaurant_rating`, and `items_count` from 3,200 historical examples—something document lookup cannot compute.
Similarly, Part C's trained ticket classifier separates noisy multi-clause complaints into fixed routing queues faster and more accurately than handbook similarity.
