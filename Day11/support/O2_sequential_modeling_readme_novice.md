# Sequential Modeling, RNNs & BERT vs. GPT (Novice Guide)

**Track:** Next-Gen AI: Deep Neural Networks

A beginner-friendly guide to working with ordered data—from time series and text to recurrent networks, BERT vs. GPT, and a hands-on RNN notebook.

---

## 1. Why Order Matters (Sequential Modeling Foundations)

- **Everyday Analogy:** Reading the words `"dog bites man"` vs. `"man bites dog"` uses the exact same words, yet the order changes everything. Time-series readings and sentences work the same way.
- **Where You See It:** Time-series forecasting, sensor streams, language modeling, speech, and translation.
- **Order Dependency:** Shuffling steps or tokens can change the meaning or trend.
- **Variable Length:** Inputs don't always have the same length—one sentence or sensor window can be shorter or longer than another.
- **Context Carryover:** What happened earlier helps you make sense of what comes next.

---

## 2. Turning Sequences Into Numbers (Tokenization & Embeddings)

- **Everyday Analogy:** Think of breaking a sentence into individual word/piece cards (**tokenization**), giving each card a rich profile card of numbers (**embeddings**), and deciding whether you want one summary answer or a sequence of outputs (**sequence mapping**).
- **Tokenization:** Splits text or sequences into discrete units (such as tokens or time steps).
- **Embeddings:** Maps discrete tokens or symbols into dense vectors of numbers so models can learn relationships between them.
- **Sequence Mapping:** Handles different input/output shapes, such as many-to-one (reading a sequence to make one prediction) or one-to-many (generating a sequence from a starting state or prompt).

---

## 3. Remembering Past Steps (Introduction to RNNs)

- **Everyday Analogy:** Imagine keeping a running notebook as you read a story: at each new word ($x_t$), you look at your previous notes ($h_{t-1}$) and update your notes ($h_t$).
- **Recurrent Update:** A Recurrent Neural Network (RNN) reuses the same weights across time steps to update a hidden state:
  $$h_t = f(h_{t-1}, x_t)$$
- **Long-Sequence Challenge:** Over very long sequences, passing signals step after step can suffer from vanishing or exploding gradients, making long-range memory harder.

---

## 4. Two Transformer Styles — BERT vs. GPT

- **Everyday Analogy:** **BERT** is like filling in a blank in a sentence after reading both the words before *and* after it. **GPT** is like writing the next word on a page one step at a time while covering up what hasn't been written yet.
- **BERT (Encoder-Only):**
  - Looks at left and right context together
  - Trained with masked language modeling
  - Commonly used for tasks like classification and information extraction
- **GPT (Decoder-Only):**
  - Predicts the next token one step at a time (autoregressively)
  - Uses causal masking so future tokens aren't peeked at during prediction
  - Commonly used for text generation and dialogue.

---

## 5. Quick Lab Steps (RNN in Jupyter Notebook)

1. **Window Sequences:** Group ordered sequence data into input-target windows.
2. **Recurrent Step:** Pass sequence steps through recurrent hidden states across time.
3. **Train Model:** Train the network to minimize loss on your sequence windows.
4. **Check Errors:** Inspect predictions and see how performance behaves across sequence lengths.