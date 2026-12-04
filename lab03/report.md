# Laboratory 3 Report — Transforming Textual and Image Data into a Machine-Understandable Format

**Course:** Introduction to Artificial Intelligence (AI–101L)  
**Deliverables:** `text_features.ipynb`, `image_features.ipynb`, `image_utils.py`, `dataset.npz`, `report.md`

---

## Part A — Text Feature Engineering (`CountVectorizer`)

### Observed Results
- **Corpus:** 3 short sentences.
- **Unigram vocabulary (`ngram_range=(1, 1)`):** 11 unique terms (`['day', 'good', 'great', 'is', 'shining', 'sun', 'sunny', 'the', 'today', 'weather', 'wonderful']`), producing a `(3, 11)` sparse `csr_matrix` with **54.5% sparsity** (18 of 33 cells are zero).
- **Silent defaults:** `lowercase=True` collapses `"The"` and `"the"` into one feature; `token_pattern='(?u)\\b\\w\\w+\\b'` requires at least 2 word characters, so the single-letter word `"a"` in Doc 3 is discarded.

### Discussion Questions (Part A)

1. **What does each column in the resulting matrix represent?**  
   Each column represents a unique vocabulary term (token) extracted from the corpus after lowercasing and applying `token_pattern`. The entry in row $i$, column $j$ is the integer frequency count of term $j$ in document $i$.

2. **In this specific numerical matrix, what is the machine-understandable format?**  
   Each document is represented as a fixed-length 11-dimensional integer vector of word counts, forming a $3 \times 11$ document–term matrix stored as a `scipy.sparse.csr_matrix`.

3. **How is this format an oversimplification of the original text data?**  
   Bag-of-Words discards word order, grammar, syntax, punctuation, capitalisation (`"The"` vs `"the"`), single-character tokens (`"a"`), and semantic context (e.g., negation or word sense).

---

## Part B — Image Feature Engineering (Grayscale & Flattening)

### Observed Results
- **Input image (`sample_photo.png`):** `240 x 320 x 3` RGB = **230,400** features.
- **After grayscale conversion (`'L'` mode):** `240 x 320` = **76,800** features (**3x reduction**, discarding all colour/hue information).
- **After flattening:** 1-D `uint8` vector of shape `(76800,)`.

### Discussion Questions (Part B)

4. **Explain how grayscale conversion acts as a simple feature engineering technique in the context of machine learning.**  
   Grayscale conversion reduces input dimensionality by two-thirds (3 RGB channels $\rightarrow$ 1 luminance channel), cutting memory and compute requirements and reducing overfitting risk whenever colour is not discriminative for the task.

5. **If the loaded image had dimensions $H \times W$ pixels, what is the length of the final flattened vector after grayscale conversion?**  
   $H \times W$ elements.

6. **Why is flattening necessary before feeding the data to a simple model such as Logistic Regression or a Support Vector Machine?**  
   Classical tabular ML algorithms require each sample to be a 1-D vector of fixed length $d$ so the dataset forms a 2-D matrix $X \in \mathbb{R}^{n \times d}$, rather than a 2-D or 3-D spatial array.

7. **What is the advantage of resizing all images to a consistent size (e.g. $64 \times 64$) before grayscale conversion and flattening, when the model must process many different images?**  
   Resizing forces every image to produce a feature vector of identical length ($64 \times 64 = 4{,}096$), which is required both to stack images into a single feature matrix $X$ and to match the fixed input dimensionality of the model.

---

## In-Lab Exercises

- **Exercise 1 (`ngram_range=(1, 2)`):** Vocabulary grew from **11** features (unigrams) to **24** features (unigrams + 13 bigrams, a **2.2x** increase). Adding bigrams captures local two-word phrases (e.g., `'the sun'`, `'sunny day'`, `'is shining'`) at the cost of higher dimensionality and sparsity.
- **Exercise 2 (Longer/repetitive document):** Adding Doc 4 (`"sun sun sun sun sun and more sun today"`, 9 tokens) increased its `'sun'` count to **6**, dominating the `'sun'` column purely through repetition. Raw counts favour longer or repetitive documents; TF–IDF (Lab 02) normalises for document length and down-weights globally frequent terms.
- **Exercise 3 (Resizing `sample_photo.png`):**
  - Original (`320 x 240` grayscale): **76,800** features.
  - `64 x 64` grayscale: **4,096** features.
  - `32 x 32` grayscale: **1,024** features.
  At `32 x 32`, fine edges and small architectural details (such as the house window frames and roof outline) blur together and become pixelated, while only coarse brightness regions (sky, ground, sun, house silhouette) remain visible.
- **Exercise 4 (`image_to_features`):** Implemented in `image_utils.py` and verified on three differently sized images (`120x80`, `300x300`, `64x200`); all three returned vectors of exact length **4,096** for `size=(64, 64)`.

---

## Home Assignment — 20-Image Dataset (`dataset.npz`)

- **Dataset:** 20 images across 2 classes (`data/class_a`: 10 circular-object images; `data/class_b`: 10 rectangular-object images), resized to $64 \times 64$ grayscale and flattened.
- **Saved arrays (`dataset.npz`):** `X` of shape `(20, 4096)` (`uint8`), `y` of shape `(20,)` (`10` class 0, `10` class 1).
- **Dimensionality analysis:** Twenty samples in a **4,096-dimensional** feature space ($n = 20 \ll d = 4{,}096$, or **0.0049 samples per feature**) is **not** a sound basis for learning due to the **curse of dimensionality**. With far more dimensions than samples, data points are extremely sparse and a linear model or SVM can easily memorise noise or background pixels rather than generalising to unseen images. Moreover, flattening destroys 2-D spatial neighbourhood structure, making the representation sensitive to small translations. A practical pipeline should either collect substantially more samples, apply dimensionality reduction such as PCA (Lab 06), or use a Convolutional Neural Network (Lab 08) that preserves spatial structure via local receptive fields and weight sharing.
