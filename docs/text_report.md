# Part C Text Classification Report

**Command run:** `.\.venv\Scripts\python.exe -m src.text`  
**Random seed & split:** Stratified 80/20 split (`random_state=42`) -> `720` training tickets, `180` test tickets (`30` per category).

---

## 1. Text Cleaning (`clean_text`) & Preprocessing (`preprocess`)

`clean_text(s)` processes each ticket in strict order:
1. Lowercase (`s.lower()`);
2. Remove URLs, order references (`order #ord000123`, `#ord000123`, `ord000123`), `@mentions`, and `#hashtags` via regular expressions (stripping URLs first so order IDs inside URLs never leave trailing path fragments behind, and keeping ordinary English uses of `order`);
3. Remove remaining punctuation and digits;
4. Tokenize on whitespace into a `list[str]`.

All **900** tickets in `data/raw/tickets.csv` were audited and verified to contain zero residual URLs, mentions, hashtags, order references, punctuation, or digits after `clean_text`.

### Five Original vs. Cleaned Tickets

| Ticket ID | Original `ticket_text` | Cleaned Tokens (`clean_text`) |
| --- | --- | --- |
| `T0545` | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `['i', 'was', 'promised', 'a', 'refund', 'but', 'nothing', 'has', 'come', 'back', 'to', 'my', 'account', 'very', 'disappointed']` |
| `T0261` | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `['incomplete', 'order', 'delivered', 'the', 'raita', 'is', 'absent']` |
| `T0773` | `Cannot log in, the otp never arrives on my phone!!!` | `['cannot', 'log', 'in', 'the', 'otp', 'never', 'arrives', 'on', 'my', 'phone']` |
| `T0471` | `cancelled my order last week and the money has not returned, please help https://help.example.com/t/5162` | `['cancelled', 'my', 'order', 'last', 'week', 'and', 'the', 'money', 'has', 'not', 'returned', 'please', 'help']` |
| `T0542` | `how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456` | `['how', 'many', 'more', 'days', 'will', 'the', 'refund', 'take', 'to', 'reflect', 'also', 'why', 'is', 'my', 'dinner', 'so', 'delayed', 'please', 'help']` |

### Stemming vs. Lemmatization

`preprocess(s)` removes stop words with scikit-learn's `ENGLISH_STOP_WORDS` and applies **NLTK `PorterStemmer`** (chosen over lemmatization).

| Corpus Word (Ticket) | `PorterStemmer` Output | Dictionary Lemma |
| --- | --- | --- |
| `delivered` (`T0261`) | `deliv` | `deliver` |
| `promised` (`T0545`) | `promis` | `promise` |
| `incomplete` (`T0261`) | `incomplet` | `incomplete` |

**Why stemming suits care-ticket routing:** `PorterStemmer` runs deterministically in memory without downloading external lexical corpora (such as WordNet) and collapses related inflectional variants (`delayed`, `delaying`, `delays` -> `delay`; `delivered`, `delivery` -> `deliv` / `deliveri`) into compact routing features where human-readable lemmas are unnecessary.

---

## 2. Corpus Bag-of-Words, TF-IDF & Manual Calculation

Over the **900** preprocessed tickets:

| Matrix | Vocabulary Size | Shape | Zero Cells (%) |
| --- | ---: | --- | ---: |
| Bag of Words (`CountVectorizer`) | 170 | `(900, 170)` | 96.13% |
| TF-IDF (`TfidfVectorizer`) | 170 | `(900, 170)` | 96.13% |

### Step-by-Step `tfidf_manual` Check (`T0545`, `doc_index = 0`, term `'refund'`)

- **Preprocessed tokens (`5` total terms):** `['promis', 'refund', 'come', 'account', 'disappoint']`
- **Term Frequency (TF):** `count('refund') / total_terms = 1 / 5 = 0.200000`
- **Document Frequency (DF):** `'refund'` appears in `129` of `900` preprocessed tickets.
- **Inverse Document Frequency (IDF):** `ln(900 / 129) = 1.942582`
- **TF-IDF:** `0.200000 × 1.942582 = 0.388516` (matches `tfidf_manual(preprocessed_docs, 0, "refund") = 0.388516` to 6 decimal places).

**Top 5 highest-scoring terms in `T0545` under `tfidf_manual`:**

| Rank | Preprocessed Term | `tfidf_manual` Score |
| ---: | --- | ---: |
| 1 | `come` | 0.716704 |
| 2 | `promis` | 0.562682 |
| 3 | `account` | 0.522548 |
| 4 | `disappoint` | 0.507943 |
| 5 | `refund` | 0.388516 |

---

## 3. Class Balance (`900` Tickets)

| Category | Ticket Count |
| --- | ---: |
| `app_or_account` | 150 |
| `food_quality` | 150 |
| `late_delivery` | 150 |
| `payment_failure` | 150 |
| `refund_status` | 150 |
| `wrong_or_missing_item` | 150 |

---

## 4. Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)

Vectorizer fitted on the **720** training tickets only; evaluated on the **180** test tickets (`30` per category). **Test Macro-F1 = `0.9500`** (exceeds `0.85` requirement).

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |

### 6 × 6 Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 |

---

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP (`models/ticket_mlp_v1.pt`)

- **Embeddings:** Lightly cleaned (`" ".join(clean_text(t))`, unstemmed) tickets encoded on CPU with `all-MiniLM-L6-v2`, verified `384` columns (`(720, 384)` train, `(180, 384)` test).
- **Network & training setup (`torch.manual_seed(42)`):** `Linear(384, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 6)`, `CrossEntropyLoss` on raw logits and integer class indices `0..5`, `Adam(lr=0.001, weight_decay=1e-4)` for `120` epochs (`zero_grad -> forward -> loss -> backward -> step`).
- **Regularization:** `Dropout(0.2)` and `weight_decay=1e-4` were used together to prevent co-adaptation and weight blow-up on a relatively small `720`-sample, `384`-dimensional training set.

### Training Loss Recorded Every 10 Epochs

| Epoch | Training Loss |
| ---: | ---: |
| 10 | 1.6907 |
| 20 | 1.5215 |
| 30 | 1.2986 |
| 40 | 1.0388 |
| 50 | 0.7815 |
| 60 | 0.5714 |
| 70 | 0.4185 |
| 80 | 0.3243 |
| 90 | 0.2592 |
| 100 | 0.2051 |
| 110 | 0.1796 |
| 120 | 0.1583 |

### Test Evaluation (`model.eval()` with `torch.no_grad()`) — **Test Macro-F1 = `0.9667`**

| Category | Precision | Recall | F1 | Support |
| --- | ---: | ---: | ---: | ---: |
| `app_or_account` | 0.9091 | 1.0000 | 0.9524 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `payment_failure` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `refund_status` | 0.9333 | 0.9333 | 0.9333 | 30 |
| `wrong_or_missing_item` | 0.9677 | 1.0000 | 0.9836 | 30 |

### 6 × 6 Confusion Matrix (Rows = True, Columns = Predicted)

| True \ Predicted | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 |
| `food_quality` | 1 | 28 | 0 | 0 | 1 | 0 |
| `late_delivery` | 1 | 0 | 28 | 0 | 1 | 0 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 |
| `wrong_or_missing_item` | 0 | 0 | 0 | 0 | 0 | 30 |

**Overfitting diagnosis:** Training loss falls steadily from `1.6907` (epoch 10) to `0.1583` (epoch 120), and in `eval()` mode final training loss (`0.1437`) and test loss (`0.1425`) are virtually identical, with training macro-F1 (`0.9681`) and test macro-F1 (`0.9667`) differing by `0.0014`. On this synthetic template-generated dataset, `105` of `180` test tickets share an exact cleaned-text match with a training ticket, so the small train–test gap reflects repeated template phrasing on this dataset rather than proof of generalization to unseen free-form phrasing.

---

## 6. Comparison, Error Analysis & Routing Choice

| Category | TF-IDF + LR F1 | MiniLM + PyTorch MLP F1 |
| --- | ---: | ---: |
| `app_or_account` | 0.9180 | 0.9524 |
| `food_quality` | 0.9655 | 0.9655 |
| `late_delivery` | 0.9508 | 0.9655 |
| `payment_failure` | 0.9677 | 1.0000 |
| `refund_status` | 0.9474 | 0.9333 |
| `wrong_or_missing_item` | 0.9508 | 0.9836 |
| **Macro-F1** | **0.9500** | **0.9667** |

### Misclassified Test Tickets (All 6 Errors from Better Classifier: MiniLM + PyTorch MLP)

| Ticket ID | Classifier | True Category | Predicted Category | Ticket Text | Likely Cause |
| --- | --- | --- | --- | --- | --- |
| `T0661` | MiniLM MLP | `food_quality` | `app_or_account` | `food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve` | Second cross-category distractor clause (`unable to update my delivery address in the application`) shifted semantic focus to `app_or_account`. |
| `T0010` | MiniLM MLP | `late_delivery` | `refund_status` | `My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665` | Explicit second complaint (`also where is my refund`) created genuine dual-intent ambiguity. |
| `T0596` | MiniLM MLP | `refund_status` | `wrong_or_missing_item` | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` | Both classifiers missed this due to strong second-clause item complaint (`packed the wrong item and forgot the extra side`). |
| `T0514` | MiniLM MLP | `refund_status` | `app_or_account` | `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` | Distractor clause (`app crashes every time I open the cart`) outweighed the opening cancellation text. |
| `T0646` | MiniLM MLP | `food_quality` | `refund_status` | `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!` | Distractor clause (`promised a refund but nothing has come back`) pulled semantic similarity toward `refund_status`. |
| `T0091` | MiniLM MLP | `late_delivery` | `app_or_account` | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` | Second complaint (`promo code field does not load and the screen goes blank`) triggered `app_or_account` in both classifiers. |

### Routing Choice (`classify_ticket`)

- **Chosen classifier:** **MiniLM + PyTorch MLP** (`models/ticket_mlp_v1.pt`), because it achieved higher test macro-F1 (`0.9667` vs `0.9500`, `6` vs `9` test errors), reached `1.0000` F1 on `payment_failure` and `0.9836` on `wrong_or_missing_item`, and reuses the `all-MiniLM-L6-v2` encoder already cached for Parts D and E. *(Note: per the brief's permitted exception, this routing classifier selection was made using test-set performance.)*
- **Smoke check:** `classify_ticket("my order has not arrived and it is late")` -> `('late_delivery', 0.9158)`.
