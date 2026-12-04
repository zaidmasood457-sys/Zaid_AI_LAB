# Laboratory 2 Report — Web Scraping, Feature Engineering, and Exploratory Data Analysis

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Deliverables:** `scraping_eda.ipynb`, `articles.csv`, `articles_raw.csv`, `two_source_corpus.csv`, `figures/*.png`, `report.md`

---

## Task 2.1 — NumPy Vectorisation Timing Comparison

Measured on $10{,}000{,}000$ random `float64` values (`np.random.rand(10_000_000)`):

| Method | Sum | Elapsed Time |
|---|---|---|
| **NumPy (`np.sum(data)`)** | `5000460.29` | `0.00457 sec` |
| **Native Python loop** | `5000460.29` | `0.80814 sec` |

**Result:** Vectorised NumPy was **177x faster** than the native Python loop while producing the exact same sum. Compiled C/SIMD loops over contiguous typed memory avoid Python's per-iteration interpreter dispatch and object-boxing overhead.

---

## Task 2.2 — Web Scraping & Acquisition

- Scraped the 5 target `techncruncher.blogspot.com` URLs using `requests` with a browser `User-Agent`, `timeout=10`, and `BeautifulSoup(..., "lxml")`.
- **4 of 5 articles** succeeded and were saved to `articles_raw.csv` (shape `(4, 3)`). The fifth URL (`cj-affiliate-ultimate-guide-to.html`) was skipped by the quality-control check (`[SKIP] Too short`) because its `<div class="post-body entry-content">` contained fewer than 100 characters inside `<p>` tags.

---

## Task 2.3 — Linguistic & Sentiment Feature Engineering

Using spaCy (`en_core_web_sm`) and TextBlob, 7 engineered features were added and saved to `articles.csv` (10 columns total):

| Article | `num_tokens` | `num_sentences` | `num_entities` | `num_nouns` | `sentiment_polarity` | `sentiment_subjectivity` |
|---|---|---|---|---|---|---|
| Top 10 AI Tools (2025) | 1188 | 47 | 24 | 321 | 0.2295 | 0.5836 |
| LimeWire AI Studio Review | 1723 | 65 | 103 | 420 | 0.2194 | 0.5736 |
| Top 10 AI Tools (2023) | 1480 | 52 | 39 | 331 | 0.1974 | 0.4364 |
| Top 10 AI Content Generator | 1319 | 63 | 89 | 271 | 0.2149 | 0.5600 |

- **Interpretation:** All four promotional tech/AI blog posts are **mildly positive** (polarity `0.20–0.23`) and **moderately subjective** (subjectivity `0.44–0.58`), consistent with review/marketing prose rather than neutral factual reporting.
- **Named Entity inspection:** Inspecting the first 15 entities of Article 1 shows `2025` (`DATE`), `10` (`CARDINAL`), `Dive Into the Top 10` (`WORK_OF_ART`), `Magic Studio` (`PERSON`), and `AI` mislabelled in places as `GPE` or `ORG`—demonstrating why inspecting raw entities is essential before trusting `num_entities` blindly.

---

## Task 2.4 — Exploratory Data Analysis & TF–IDF

Exported figures in `figures/`:
1. `01_title_length_dist.png` — Histogram + KDE of `title_length`
2. `02_sentiment_polarity_dist.png` — Histogram + KDE of `sentiment_polarity`
3. `03_pairplot.png` — Pairwise scatter/distribution plot of numeric features
4. `04_tfidf_top20.png` — Top 20 TF–IDF terms (`stop_words='english'`)

- **Correlation findings:** `num_sentences` and `num_entities` correlate strongly (`r = 1.00` on $n = 4$), and `num_tokens` correlates positively with both (`r = 0.64–0.65`).
- **TF–IDF interpretation:** With English stop words removed, the top terms (`content`, `ai`, `tool`, `month`, `limewire`, `creators`, `tools`, `plan`, `features`, `free`) accurately reflect the corpus themes (AI content creation tools and SaaS pricing/features).

---

## In-Lab Exercises (1–4)

1. **Exercise 1 (Two custom URLs & selector diagnosis):**  
   Added `https://www.python.org/about/` and `https://docs.python.org/3/tutorial/index.html`. Both returned HTTP 200, and both failed to match `h3.post-title` and `div.post-body entry-content` (`False` for both). Inspecting their HTML explains why: `python.org/about/` uses `<h1 class="call-to-action">` for its heading and `<section class="main-content">` for body text, while `docs.python.org` uses an unclassed `<h1>` and `<div class="body">`. Those selectors are specific to Blogspot templates.
2. **Exercise 2 (Extended features):**  
   Added `num_verbs` (`140–200` across the 4 articles) and `avg_sentence_length` (`20.94–28.46` tokens/sentence), and plotted both in `figures/05_pairplot_extended.png`.
3. **Exercise 3 (KDE over $n = 4$–$5$ points):**  
   A kernel density estimate over 4–5 points must **not** be reported as a population distribution because each point contributes a wide Gaussian kernel, making the curve's shape an artefact of bandwidth selection and tiny-sample noise rather than true population density. Instead, plot exact observations (strip/rug/dot plot) with median and range/IQR, and collect a larger sample ($n \ge 30$–$50+$) before fitting a KDE.
4. **Exercise 4 (TF–IDF with `stop_words=None`):**  
   Removing `stop_words='english'` floods the top-20 list with 14 grammatical function words (`and`, `as`, `can`, `for`, `in`, `is`, `it`, `of`, `that`, `the`, `to`, `with`, `you`, `your`), pushing out domain-specific terms like `creators`, `video`, `generate`, and `platform`.

---

## Home Assignment — Two-Blog Comparison ($n = 20$ Articles)

Scraped **10 articles** from `techncruncher.blogspot.com` and **10 articles** from `pythoninsider.blogspot.com` (saved in `two_source_corpus.csv`, plotted in `figures/06_home_assignment_comparison.png`):

| Source | Articles | Mean Sentiment Polarity | Mean Noun Density (`num_nouns / num_tokens`) |
|---|---|---|---|
| `techncruncher` | 10 | `0.1870` | `0.2398` |
| `pythoninsider` | 10 | `0.1632` | `0.2011` |
| **Difference (`techncruncher - pythoninsider`)** | — | **`+0.0238`** | **`+0.0387`** |

**Sample-size interpretation:** Although `techncruncher` shows slightly higher mean sentiment polarity (`+0.0238` on a $[-1, 1]$ scale) and higher noun density (`+0.0387`, ~3.9 percentage points), with only **$n = 10$ articles per blog**, this difference—particularly the tiny `0.0238` polarity gap—is small relative to within-blog article variance and could easily arise from topic selection or sampling noise rather than a stable editorial difference. Larger, time-matched samples and formal hypothesis testing (e.g., two-sample $t$-test or Mann–Whitney $U$ test with confidence intervals) would be needed before drawing population-level conclusions.
