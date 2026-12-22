# Text classification report (Part C)

## Part C Step 1 - Text cleaning, vectors and TF-IDF baseline

### Text cleaning and preprocessing

`clean_text(s)` runs these steps in order on one ticket:

1. Lowercase the text.
2. Remove web addresses (for example `https://help.example.com/t/6474`), user
   mentions (`@support`), whole order references (`order #ORD003456`) and
   hashtags (`#worstservice`) with regular expressions.
3. Remove punctuation and digits, which also turns punctuation into spaces.
4. Split into words and join them with single spaces.

`preprocess(s)` calls `clean_text(s)`, removes English stop words from
scikit-learn's built-in `ENGLISH_STOP_WORDS` list, and then applies **Porter
stemming** with NLTK's `PorterStemmer`. On all 900 tickets, `clean_text` leaves
no web address, mention, hashtag, order reference, punctuation or digit.

| Ticket | Original text | clean_text | preprocess |
| --- | --- | --- | --- |
| T0631 | The biryani smelled bad and the rice was not fresh, kindly resolve!!! https://help.example.com/t/2171 @support #worstservice | the biryani smelled bad and the rice was not fresh kindly resolve | biryani smell bad rice fresh kindli resolv |
| T0542 | how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456 | how many more days will the refund take to reflect also why is my dinner so delayed please help | day refund reflect dinner delay help |
| T0456 | PLEASE SHARE THE REFUND REFERENCE, AMOUNT NOT RECEIVED, THIS IS URGENT @support #worstservice | please share the refund reference amount not received this is urgent | share refund refer receiv urgent |
| T0161 | GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT | got paneer instead of chicken wrong item delivered this is urgent | got paneer instead chicken wrong item deliv urgent |
| T0545 | I was promised a refund but nothing has come back to my account, very disappointed!!! | i was promised a refund but nothing has come back to my account very disappointed | promis refund come account disappoint |

`preprocess` drops stop words and stemmed forms that carry no routing meaning.
The five rows in the table are five distinct tickets.

**Stemming versus lemmatization.** I chose stemming (Porter). It strips word
endings with fixed rules, so it is fast, needs no dictionary or part-of-speech
tags, and maps all forms of a care word to one shared token that helps routing.
Lemmatization returns real dictionary words, but it needs a lexicon and, for
correct verb forms, a POS tagger. Three words from this corpus where the two
techniques differ:

| Word in corpus | Stemming (chosen): Porter | Lemmatization would give | Note |
| --- | --- | --- | --- |
| charged | charg | charge | Stemming cuts the ending; lemma is a real word. |
| promised | promis | promise | Stemming leaves a root that is not a word. |
| updating | updat | update | Stemming merges update/updating/updated. |

Stemming gives roots such as `charg` and `promis` that are not English words,
but for a text classifier this is fine because the classifier only needs
consistent tokens for the same meaning.

### Bag-of-Words and TF-IDF matrices

Both matrices are built over the 900 preprocessed tickets with scikit-learn
defaults (`CountVectorizer()` and `TfidfVectorizer()`), which use single words
as terms.

| Matrix | Vocabulary size | Shape | Non-zero cells | Zero cells |
| --- | --- | --- | --- | --- |
| Bag of Words (CountVectorizer) | 170 | 900 x 170 | 5,928 | 96.1255% |
| TF-IDF (TfidfVectorizer) | 170 | 900 x 170 | 5,928 | 96.1255% |

Both matrices have the same 170-word vocabulary and shape 900 x 170. Almost
all cells are zero (96.1255% for BoW and 96.1255% for TF-IDF)
because each short ticket contains only a few of the 170 words. BoW stores raw
counts; TF-IDF stores counts weighted down when a word appears in many tickets
(its inverse document frequency) and normalised by the row length.

### `tfidf_manual` step by step

`tfidf_manual(corpus, doc_index, term)` uses the brief's formulas:
TF = (count of the term in the document) / (total terms in the document) and
IDF = log(total documents / documents containing the term), where `log` is the
natural logarithm. It returns TF x IDF.

Worked example: ticket **T0545**, term **`refund`**.

- Original ticket: I was promised a refund but nothing has come back to my account, very disappointed!!!
- Preprocessed ticket: `promis refund come account disappoint` (5 terms)
- Count of `refund` in the ticket: 1
- Total documents N = 900
- Documents that contain `refund`: 129
- TF = 1 / 5 = 0.2000
- IDF = ln(900 / 129) = ln(6.976744) = 1.9426
- TF-IDF = 0.2000 x 1.9426 = **0.3885**

`tfidf_manual` returns 0.388516, which is 0.3885 to four
decimal places, so the arithmetic above matches the function.

The five highest-scoring terms of the same ticket under `tfidf_manual`:

| Term | Count in ticket | Total terms | TF | Documents with term | IDF | TF-IDF |
| --- | --- | --- | --- | --- | --- | --- |
| come | 1 | 5 | 0.2000 | 25 | 3.5835 | 0.7167 |
| promis | 1 | 5 | 0.2000 | 54 | 2.8134 | 0.5627 |
| account | 1 | 5 | 0.2000 | 66 | 2.6127 | 0.5225 |
| disappoint | 1 | 5 | 0.2000 | 71 | 2.5397 | 0.5079 |
| refund | 1 | 5 | 0.2000 | 129 | 1.9426 | 0.3885 |

A ticket restated as a short list of top terms: `come`, `promis`, `account`, `disappoint`, `refund`.
Note: scikit-learn's `TfidfVectorizer` uses a smoothed IDF and L2 row
normalisation, so its cell values differ from `tfidf_manual`; the function
follows the exact formulas in the brief.

### Class balance

| Category | Tickets | Share |
| --- | --- | --- |
| app_or_account | 150 | 16.67% |
| food_quality | 150 | 16.67% |
| late_delivery | 150 | 16.67% |
| payment_failure | 150 | 16.67% |
| refund_status | 150 | 16.67% |
| wrong_or_missing_item | 150 | 16.67% |

The six categories each have exactly 150 tickets, so the data is balanced and
accuracy is a fair headline metric. Macro-F1 is still used because it weights
each category equally.

### Classifier 1: TF-IDF + logistic regression

The 900 tickets are split 80/20 with `train_test_split(..., test_size=0.2,
random_state=42, stratify=category)`: **720 train** and **180 test**
tickets, with 30 test tickets per category. A `Pipeline` holds
`TfidfVectorizer()` (single words) and
`LogisticRegression(max_iter=1000, random_state=42)`. The vectoriser is fitted
on the training tickets only, so test vocabulary and test IDF values never
affect training.

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9032 | 0.9333 | 0.9180 | 30 |
| food_quality | 1.0000 | 0.9333 | 0.9655 | 30 |
| late_delivery | 0.9355 | 0.9667 | 0.9508 | 30 |
| payment_failure | 0.9375 | 1.0000 | 0.9677 | 30 |
| refund_status | 1.0000 | 0.9000 | 0.9474 | 30 |
| wrong_or_missing_item | 0.9355 | 0.9667 | 0.9508 | 30 |
| macro avg | 0.9519 | 0.9500 | 0.9500 | 180 |

**Test macro-F1 = 0.9500**, test accuracy = 0.9500. The target in
the brief is macro-F1 of at least 0.85.

Confusion matrix on the test set (rows = true category, columns = predicted
category):

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 28 | 0 | 1 | 1 | 0 | 0 |
| food_quality | 1 | 28 | 0 | 0 | 0 | 1 |
| late_delivery | 1 | 0 | 29 | 0 | 0 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 1 | 27 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Each row sums to 30, which is the true test count per category. The fitted
pipeline is saved to `models/ticket_tfidf_v1.pkl` with joblib.

Classifier 2, the comparison, the error analysis and `classify_ticket` are in
Step 2 below.

## Part C Step 2 - Sentence embeddings, PyTorch classifier and comparison

### Sentence embeddings and the same split

The lightly cleaned tickets (`clean_text` only, no stop-word removal and no
stemming) are encoded with `all-MiniLM-L6-v2` from sentence-transformers.
The embedding matrix has shape **900 x 384**, and the code
asserts that it has exactly **384** columns. Each row is L2-normalised.
Classifier 2 uses the same stratified 80/20 split as classifier 1:
**720 train** and **180 test** tickets (30 per category), with
`random_state=42` and `stratify=category`.

### Classifier 2: PyTorch network and training setup

- **Network:** `Linear(384, 64)` -> `ReLU` ->
  `Dropout(0.3)` -> `Linear(64, 6)`. Two
  `nn.Linear` layers with a ReLU between them; the last layer returns **raw
  logits** (no softmax inside the model).
- **Loss:** `nn.CrossEntropyLoss()` on the raw logits and integer class
  labels (0 to 5). `CrossEntropyLoss` applies log-softmax internally.
- **Optimiser:** `Adam` with learning rate **0.001**.
- **Epochs:** **150** full-batch epochs on the training tickets.
- **Five-step loop (in this order):** `optimizer.zero_grad()` (clear
  gradients), `logits = model(X)` (forward pass), `loss = criterion(logits,
  y)` (loss), `loss.backward()` (backward pass), `optimizer.step()` (parameter
  update).
- **Regularization:** **dropout 0.3** after the ReLU. I chose dropout
  because the training set has only 720 tickets and each ticket has 384 input
  numbers, so the network can memorise. Dropout randomly sets 30% of hidden
  units to zero during each training step, so the network must spread evidence
  over many units and overfits less.
- **Seed:** `torch.manual_seed(42)` before training for repeatable results.

Training loss recorded every 10 epochs:

| Epoch | Training loss |
| --- | --- |
| 10 | 1.7293 |
| 20 | 1.6206 |
| 30 | 1.4782 |
| 40 | 1.3061 |
| 50 | 1.1211 |
| 60 | 0.9432 |
| 70 | 0.7737 |
| 80 | 0.6336 |
| 90 | 0.5226 |
| 100 | 0.4280 |
| 110 | 0.3736 |
| 120 | 0.3109 |
| 130 | 0.2770 |
| 140 | 0.2516 |
| 150 | 0.2187 |

### Classifier 2 test results (evaluation mode, no gradients)

The test tickets are scored with `model.eval()` and `torch.no_grad()`, so
dropout is off and no weight updates happen. Prediction is the index with the
largest softmax probability.

| Category | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| app_or_account | 0.9375 | 1.0000 | 0.9677 | 30 |
| food_quality | 1.0000 | 0.9667 | 0.9831 | 30 |
| late_delivery | 0.9655 | 0.9333 | 0.9492 | 30 |
| payment_failure | 1.0000 | 1.0000 | 1.0000 | 30 |
| refund_status | 0.9333 | 0.9333 | 0.9333 | 30 |
| wrong_or_missing_item | 0.9667 | 0.9667 | 0.9667 | 30 |
| macro avg | 0.9672 | 0.9667 | 0.9667 | 180 |

**Test macro-F1 = 0.9667**, test accuracy = 0.9667
(training accuracy = 0.9597). Confusion matrix on the test set
(rows = true category, columns = predicted category):

| True \ Predicted | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- |
| app_or_account | 30 | 0 | 0 | 0 | 0 | 0 |
| food_quality | 0 | 29 | 0 | 0 | 1 | 0 |
| late_delivery | 1 | 0 | 28 | 0 | 1 | 0 |
| payment_failure | 0 | 0 | 0 | 30 | 0 | 0 |
| refund_status | 1 | 0 | 0 | 0 | 28 | 1 |
| wrong_or_missing_item | 0 | 0 | 1 | 0 | 0 | 29 |

Each row sums to 30. What the loss values and train-versus-test behaviour say:
The training loss falls steadily from 1.7293 at epoch 10 to 0.2187 at epoch 150. Training accuracy is 0.9597 and test accuracy is 0.9667 (gap -0.0069), so the network generalises well and the falling loss is not just memorising the training set.

The network weights are saved to `models/ticket_mlp_v1.pt`.

### Classifier comparison

| Classifier | Macro-F1 | app_or_account | food_quality | late_delivery | payment_failure | refund_status | wrong_or_missing_item |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Classifier 1: TF-IDF + logistic regression | 0.9500 | 0.9180 | 0.9655 | 0.9508 | 0.9677 | 0.9474 | 0.9508 |
| Classifier 2: sentence embeddings + PyTorch network | 0.9667 | 0.9677 | 0.9831 | 0.9492 | 1.0000 | 0.9333 | 0.9667 |

**Better classifier: Classifier 2** (macro-F1 0.9667 versus
0.9500).

### Error analysis

Wrong predictions on the test set, starting with the better classifier and
adding the other classifier's wrong tickets that are not already listed:

| Ticket | Ticket text | True category | Predicted category | Classifier | Likely cause |
| --- | --- | --- | --- | --- | --- |
| T0010 | My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665 | late_delivery | refund_status | Classifier 2 (embeddings + MLP, better) | Second distracting complaint: a very late order that also asks about a refund, so the refund words pull the prediction to refund_status. |
| T0596 | Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!! | refund_status | wrong_or_missing_item | Classifier 2 (embeddings + MLP, better) | Second distracting complaint: money not returned plus a packed wrong item; the wrong-item words are specific to wrong_or_missing_item. |
| T0514 | cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice | refund_status | app_or_account | Classifier 2 (embeddings + MLP, better) | Second distracting complaint: a cancelled order with money not returned also says the app crashes, which matches app_or_account cues. |
| T0177 | MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice | wrong_or_missing_item | late_delivery | Classifier 2 (embeddings + MLP, better) | Second distracting complaint: the missing cold coffee also mentions a delivery partner taking forever, which matches late_delivery cues. |
| T0646 | The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!! | food_quality | refund_status | Classifier 2 (embeddings + MLP, better) | Second distracting complaint: cold stale food also says a promised refund has not come back, which matches refund_status cues. |
| T0091 | the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank | late_delivery | app_or_account | Classifier 2 (embeddings + MLP, better) | Vocabulary overlap: the late-delivery complaint also has technical app words (promo code, screen blank), which pull it to app_or_account. |
| T0547 | refund shows processed but I have not received it in my bank, also transaction declined error but balance reduced, thanks | refund_status | payment_failure | Classifier 1 (TF-IDF + LR) | Vocabulary overlap: refund, bank and transaction declined appear together, so refund_status and payment_failure share many words. |
| T0744 | FOUND A HAIR IN MY BUTTER NAAN, THIS IS UNHYGIENIC, ALSO THE APP CRASHES EVERY TIME I OPEN THE CART | food_quality | app_or_account | Classifier 1 (TF-IDF + LR) | Second distracting complaint: a hair in the naan also says the app crashes, and the app-crash words pull it to app_or_account. |
| T0836 | kyc verification is stuck and I cannot continue, also the delivery partner is taking forever and the tracker is stuck | app_or_account | late_delivery | Classifier 1 (TF-IDF + LR) | Vocabulary overlap: 'stuck' and 'cannot continue' appear in both KYC/app tickets and delivery-delay tickets, so the two issues are ambiguous. |
| T0685 | the masala dosa was spilled everywhere and the packing was leaking, also the item I paid for is missing in the delivery order #ORD001101 | food_quality | wrong_or_missing_item | Classifier 1 (TF-IDF + LR) | Second distracting complaint: spilled, leaking packing also says an item is missing, and the missing-item words pull it to wrong_or_missing_item. |
| T0756 | unable to update my delivery address in the application, also the wallet payment did not go through yet money is gone order #ORD001761 | app_or_account | payment_failure | Classifier 1 (TF-IDF + LR) | Second distracting complaint: a delivery-address update problem also mentions a wallet payment that did not go through, which matches payment_failure cues. |

There are 11 distinct wrong test tickets in the table. Most
errors are tickets with two complaints joined by "also": the second complaint
has stronger vocabulary for another category and pulls the prediction away
from the true category. Other errors come from vocabulary overlap between two
categories (for example `refund` and `payment` words, or `stuck` in app and
delivery tickets).

### Chosen classifier and `classify_ticket`

I choose **Classifier 2 (sentence embeddings + PyTorch network)** for routing in Parts E and F. It has the higher
test macro-F1 (0.9667 versus
0.9500), and sentence embeddings handle short tickets
with different wording better than a fixed word list. Limitation: this choice
uses test macro-F1, which is the one test-set exception allowed for Part C in
the brief.

`classify_ticket(text)` in `src/text.py` cleans the text with `clean_text`,
encodes it with `all-MiniLM-L6-v2`, runs the saved network in evaluation mode,
and returns `(category, confidence)` where confidence is the largest softmax
probability. Check: `classify_ticket("my order has not arrived and it is
late")` returns **('late_delivery', 0.8651)**.
