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

Step 2 will add classifier 2 (sentence embeddings and a PyTorch network), the
classifier comparison, the error analysis and `classify_ticket`.
