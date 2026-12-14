### Sequential Modeling

* 1. What Is Sequential Modeling?
    - Order-aware learning:
        - Position changes meaning- for example, "dog bit man" vs. "man bit dog".
    - Context carryover:
        - Earlier words or readings shape the current one-for example, "not good" flips sentiment compared to "good".
    - Variable-length handling: Inputs can grow or shrink without fixed columns—for example, a 5-word chat message vs. a 50-word ticket.

* 2. When to Use Sequential Modeling?
    - Order flips meaning: 
        - Text, code, and speech—for example, "bank deposit" vs. "river bank".
    - Time dynamics matter:
        - Live telemetry and sensor streams—for example, CPU load rising from 20% to 95% over 3 minutes signals a spike.
    - Conditioned outputs: 
        - Tasks where each step depends on past steps—for example, typing "rain is" and predicting "falling".

* 3. Types
    - **RNNs (Recurrent Neural Networks):**
        - Read one step at a time and pass memory forward—for example, updating a running risk score after each incoming sensor tick.
    - **BERT (Bidirectional Encoder Representations from Transformers):**
        - Read both sides of a sentence together—for example, resolving "apple" in "apple pie" vs. "iPhone apple".
    - **GPT (Generative Pre-trained Transformers):**
        - Predict the next item from left to right—for example, continuing "The bowler yorked the" into "batter".

 ## 1. Sequential Modeling Foundations

- **Core Applications:** Time-series forecasting, sensor streams, language modeling, speech, and translation
- **Order Dependency:** Changing token or time order alters sequence meaning
- **Variable Length:** Sequences can span unequal lengths across inputs or examples
- **Context Carryover:** Earlier steps provide context that informs later predictions

---

## 2. Representing & Mapping Sequences

- **Tokenization:** Splits text or time steps into discrete units
- **Embeddings:** Maps discrete tokens or symbols into dense vector representations
- **Sequence Mapping:** Supports patterns such as many-to-one and one-to-many sequence structures

## 3. Introduction to RNNs

- **Recurrent Update:** Uses shared weights across time steps to update a recurrent hidden state:
  $$h_t = f(h_{t-1}, x_t)$$
- **Long-Sequence Challenge:** Long sequences risk vanishing or exploding gradients as signals propagate across many time steps


## 4. Transformer Paradigms — BERT vs. GPT

- **BERT (Encoder-Only):**
  - Reads left and right context together
  - Trained with masked language modeling
  - Well suited for tasks such as classification and extraction
- **GPT (Decoder-Only):**
  - Predicts the next token autoregressively
  - Uses causal masking over past tokens
  - Well suited for generation and dialogue