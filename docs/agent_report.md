# Part E Care Agent Evaluation Report

**Commands run:** `.\.venv\Scripts\python.exe -m src.tools` and `.\.venv\Scripts\python.exe -m src.agent`  
**Context-window guard:** `MAX_CONTEXT_TOKENS = 150` whitespace-separated words (`src/memory.py`)

---

## 1. Implemented Rule Table (`src/agent.py`)

`run_agent(message, session)` executes **Perceive -> Reason -> Act -> Observe**, records `ticket_category` in session metadata (and in some trace entries’ `thought` text), and picks tools using the priority rules below:

| Priority | Input or Intent | Tools Called | Primary Answer Source & Grounding |
| ---: | --- | --- | --- |
| 1 | Empty/whitespace message, or bad order ID (such as `ORD00026`, ignoring words like `order`) | None (`trace = []`) | Direct polite reply |
| 2a | Well-formed order ID (`ORDxxxxxx`) missing from records | `get_order_details` once | Direct polite not-found refusal |
| 2b | **Order ID found in the records — risk request** (beats policy if both cues appear) | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `[MODEL]` first chunk attributing `model_v2`, `P01`, and `P12` |
| 2c | **Order ID found in the records — policy question** | `get_order_details`, `check_delay_compensation`, `search_policy` | Top handbook chunk if score `>= MIN_SCORE`, else `No policy found for this question.` |
| 2d | **Order ID found in the records — order summary / delay** | `get_order_details`, `check_delay_compensation` | `[P01]` order summary (delay minutes and INR credit) |
| 3 | Question asking what the user asked earlier (no order ID) | None (`trace = []`) | Top recalled past turn (`Turn N`) tagged `[MEMORY]` |
| 4 | Question recalling user identity or last order (no order ID) | None (`trace = []`) | Saved key facts (`name`, `city`, `last_order_id`) tagged `[MEMORY]` |
| 5 | Follow-up about lateness or compensation using remembered order | `get_order_details`, `check_delay_compensation` | `[P01]` delay and INR credit for the remembered order |
| 6 | Greeting or profile introduction without an order or policy request | None (`trace = []`) | Saved greeting/profile facts tagged `[MEMORY]` |
| 7 | **Any remaining message** | `search_policy` | Top-3 chunks gated by `MIN_SCORE = 0.2072` (`No policy found for this question.` if below) |

---

## 2. Validation & Distractor Preservation Checks

- **Empty input (`""`):** `trace = []` -> `"Please enter a non-empty care question or order ID (for example ORD000266) so I can help."`
- **Whitespace-only input (`"   \n\t  "`):** `trace = []` -> `"Please enter a non-empty care question or order ID (for example ORD000266) so I can help."`
- **Malformed order ID (`"Where is ORD00026?"`):** `trace = []` -> `"The order ID ORD00026 appears malformed. Please provide an order ID starting with ORD followed by exactly six digits (for example ORD000266)."`
- **Unknown well-formed order ID (`"ORD999999 never reached me"`):** `trace = ['get_order_details']` (exactly 1 call returning not-found error) -> `"I could not find order ORD999999 in our records. Please double-check the order ID and try again."`
- **Distractor wording (`"money got debited from my account on my order"` after Turn 1):** `"order"` was not flagged as a malformed ID, and `"from my"` did not overwrite `facts['city']` (`{'name': 'Aarav', 'city': 'Pune'}` preserved).

---

## 3. 12-Turn Scripted Session Transcript

The word count covers the recent conversation sent to the prompt, before the current message is added. When older turns fall outside that view, their saved facts and searchable user messages remain available. Every prompt also includes saved key facts, that trimmed conversation view, and recalled turns inside `### History` when available.

| Turn | User Message | Tools Called | Prompt Buffer Words | Older Turns Dropped? | Recalled Past Turns (Turn, Cosine) | Answer & Supplying Component |
| ---: | --- | --- | ---: | --- | --- | --- |
| 1 | `Hi, I am Aarav from Pune.` | None (`[]`) | 0 | No | `[]` | `Hello Aarav from Pune! I have saved your details and am ready to help with your order or policy questions. [MEMORY]` *(Key facts extracted `Aarav`, `Pune`)* |
| 2 | `My order ORD000266 was very late.` | `get_order_details`, `check_delay_compensation` | 27 | No | `(1, 0.1524)` | `Order ORD000266 arrived 104 minutes after the promised 30-minute ETA (134 minutes actual). Under late delivery compensation, you receive INR 100 wallet credit. [P01]` *(Tools + P01)* |
| 3 | `Will I get any compensation for it?` | `get_order_details`, `check_delay_compensation` | 57 | No | `(2, 0.1132)`, `(1, 0.0451)` | `For your remembered order ORD000266, delivery was delayed by 104 minutes (promised 30 vs actual 134 minutes), so you qualify for INR 100 compensation under policy P01. [P01]` *(Key facts `last_order_id=ORD000266` + P01 tools)* |
| 4 | `Also what is the refund timeline for UPI?` | `search_policy` | 92 | No | `(2, 0.2707)`, `(3, 0.2178)` | `Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]` *(RAG P02)* |
| 5 | `Can I use two promo codes next time?` | `search_policy` | 145 | No | `(2, 0.2399)`, `(3, 0.1533)` | `Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08]` *(RAG P08)* |
| 6 | `How do I change my registered mobile number?` | `search_policy` | 123 | **Yes** | `(5, 0.2203)`, `(2, 0.1347)` | `The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09]` *(RAG P09)* |
| 7 | `Do Gold members get free delivery?` | `search_policy` | 130 | **Yes** | `(2, 0.1921)`, `(3, 0.1879)` | `Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11]` *(RAG P11)* |
| 8 | `The app freezes on the cart page.` | `search_policy` | 115 | **Yes** | `(2, 0.1882)`, `(7, 0.1296)` | `For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10]` *(RAG P10)* |
| 9 | `What is the cancellation fee after the restaurant accepts?` | `search_policy` | 121 | **Yes** | `(4, 0.3241)`, `(7, 0.3065)` | `An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07]` *(RAG P07)* |
| 10 | `Is Cash on Delivery allowed for a 2500 rupee order?` | `search_policy` | 131 | **Yes** | `(7, 0.4200)`, `(9, 0.2303)` | `Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06]` *(RAG P06)* |
| 11 | `Remind me which order I complained about and what is my name?` | None (`[]`) | 134 | **Yes** | `(2, 0.4922)`, `(3, 0.1880)` | `Your name is Aarav from Pune, and the order you complained about is ORD000266. [MEMORY]` *(Supplied by **Key Facts** dictionary after Turns 1 & 2 dropped from buffer view)* |
| 12 | `What did I ask earlier about changing my number?` | None (`[]`) | 120 | **Yes** | **`(6, 0.5552)`**, `(11, 0.3059)` | `Earlier in Turn 6, you asked: "How do I change my registered mobile number?" [MEMORY]` *(Supplied by **Vector Memory** recalling Turn 6 at cosine `0.5552`)* |

- **Context-window guard verified:** `history_for_prompt()` never exceeded `150` words (max `145` at Turn 5) and dropped older turns from Turn 6 onward, while key facts and vector memory remained intact for Turns 11 and 12.

---

## 4. Eight Single-Message Scenarios + Risk Tool Verification

| # | Message | Tools Called | Delay / Compensation | Expected | Match? |
| ---: | --- | --- | --- | --- | --- |
| 1 | `ORD000266 was delivered so late, what do I get?` | `get_order_details`, `check_delay_compensation` | `104 min` / `INR 100` (`[P01]`) | `delay 104, INR 100, policy P01` | Yes |
| 2 | `Order ORD000047 arrived late` | `get_order_details`, `check_delay_compensation` | `58 min` / `INR 50` (`[P01]`) | `delay 58, INR 50, policy P01` | Yes |
| 3 | `ORD000009 reached after a long wait` | `get_order_details`, `check_delay_compensation` | `30 min` / `INR 50` (`[P01]`) | `delay 30, INR 50, policy P01` | Yes |
| 4 | `ORD000001 was a bit late` | `get_order_details`, `check_delay_compensation` | `29 min` / `INR 0` (`[P01]`) | `delay 29, INR 0` | Yes |
| 5 | `ORD000002 was fine, just checking the status` | `get_order_details`, `check_delay_compensation` | `8 min` / `INR 0` (`[P01]`) | `delay 8, INR 0` | Yes |
| 6 | `ORD999999 never reached me` | `get_order_details` | Not found -> polite refusal | Only `get_order_details`, polite refusal | Yes |
| 7 | `Where is ORD00026?` | None (`[]`) | Rejected -> validation reply | Malformed ID rejected, no tool | Yes |
| 8 | `How long does a card refund take?` | `search_policy` | Cited `[P02]` | `search_policy` used, `[P02]` cited | Yes |

- **Additional refund-risk tool scenario:** `"What is the refund risk for ORD000266?"` called `['get_order_details', 'check_delay_compensation', 'predict_refund_risk']` and returned `Model model_v2 predicts refund risk probability 0.7989 for order ORD000266 (threshold 0.20, high_risk=True). Under P01, the delivery delay is 104 minutes with INR 100 wallet credit. Under P12, high-risk orders receive human review before any automatic rejection. [MODEL]`.
- **Policy question with explicit order ID:** `"How long does a card refund take for ORD000266?"` called `['get_order_details', 'check_delay_compensation', 'search_policy']` and returned the `P02` card refund timeline (`Approved refunds go back to the original payment method... [P02]`). Empty or `< MIN_SCORE` `search_policy` results return `No policy found for this question.`.
- **Order delay duration check:** `"How long was ORD000266 delayed?"` routed cleanly to the order summary (`['get_order_details', 'check_delay_compensation']`) rather than general policy search, answering `104 minutes` (`INR 100` wallet credit, `[P01]`).
- **Whole-word boundary check:** `"ORD000266 apple pie order arrived late"` did not falsely match `app` inside `apple`; it called `['get_order_details', 'check_delay_compensation']` and returned the `P01` delay compensation reply.

---

## 5. Single Agent vs. Multi-Agent Design

- One agent is enough here because order checks, policy lookup, and memory are part of the same care conversation.
- It can carry a verified order ID from one message to the next.
- I would split the workflow if order checks and escalations needed separate systems or approval steps.
- An Order Support Agent would pass the verified order ID, delay, compensation, and risk flag to a Policy and Escalation Agent.
- The Policy and Escalation Agent would add the relevant policy and flag cases that need human review.
- The care reply would include the verified order facts, the policy source, and the next step.
