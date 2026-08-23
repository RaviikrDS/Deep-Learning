# Transformer

This is the most important flow to understand:

```text
RNN / LSTM
     ↓
Sequential processing is slow
Long-range dependencies are difficult
     ↓
Transformer
     ↓
Attention mechanism
     ↓
Encoder / Decoder architectures
     ↓
BERT | GPT | RoBERTa | T5
```

The best interview strategy is to understand:

> **Why Transformer? → Attention → Self-Attention → Multi-Head Attention → Encoder → Decoder → Encoder-Decoder → BERT → GPT → RoBERTa → T5**

---

# 1. What is a Transformer?

A **Transformer** is a deep learning architecture designed for processing sequential data using **attention mechanisms instead of recurrence**.

It was introduced in the paper:

> **Attention Is All You Need**

The key idea is:

> Instead of processing tokens one by one like RNNs, a Transformer can model relationships between tokens using attention.

Example:

```text
"The animal didn't cross the street because it was too tired."
```

To understand **"it"**, the model needs to determine which earlier word it refers to.

Attention helps the model focus on relevant words.

---

# 2. Why Do We Need Transformers?

## Problem with RNN

RNN processes data sequentially.

```text
Word1 → Word2 → Word3 → Word4
```

Problems:

### 1. No Parallel Processing

The next token depends on the previous hidden state.

```text
h1 → h2 → h3 → h4
```

This makes training slower.

### 2. Long-Term Dependency Problem

Although LSTM and GRU improve memory, very long sequences can still be difficult.

### 3. Sequential Bottleneck

Information must pass through multiple time steps.

---

## Transformer Solution

Transformers use attention.

```text
All Tokens
     ↓
Self-Attention
     ↓
Each token learns relationships
with other tokens
```

Example:

```text
I love learning Deep Learning
```

Instead of processing strictly one by one:

```text
I ───────────────┐
love ────────────┼──→ Self-Attention
learning ────────┤
Deep ────────────┤
Learning ────────┘
```

---

# 3. High-Level Transformer Architecture

The original Transformer has:

```text
          Input
            ↓
     ┌─────────────┐
     │   Encoder   │
     └─────────────┘
            ↓
        Context
            ↓
     ┌─────────────┐
     │   Decoder   │
     └─────────────┘
            ↓
          Output
```

The original architecture is:

```text
Input Tokens
     ↓
Embedding
     +
Positional Encoding
     ↓
Encoder Stack
     ↓
Encoder Output
     ↓
Decoder Stack
     ↓
Linear Layer
     ↓
Softmax
     ↓
Output Tokens
```

---

# 4. Why Positional Encoding?

Self-attention itself does not inherently know the order of tokens.

These two sentences contain similar words:

```text
Dog bites man
```

```text
Man bites dog
```

But the meaning is completely different.

Therefore, positional information is added.

```text
Token Embedding
       +
Position Information
       ↓
Transformer Input
```

Conceptually:

[
Input = TokenEmbedding + PositionalEncoding
]

---

# 5. Attention Intuition

Attention means:

> **When processing a token, how much importance should I give to other tokens?**

Example:

```text
"The cat sat on the mat because it was tired."
```

When processing:

```text
it
```

The model may assign higher attention to:

```text
cat → High Attention
mat → Low Attention
```

---

# 6. Query, Key, and Value (Q, K, V)

Every token is transformed into:

* Query (Q)
* Key (K)
* Value (V)

Simple intuition:

```text
Query → What am I looking for?
Key   → What information do I contain?
Value → What information should I provide?
```

---

## Example Intuition

Suppose the current word is:

```text
"it"
```

Its Query compares with Keys of other words.

```text
Query("it")
       ↓
Compare with:

Key("cat") → High Score
Key("mat") → Low Score
```

The attention score determines how much information from each Value should be used.

---

# 7. Self-Attention

Self-attention means:

> Each token attends to other tokens in the same sequence.

The formula is:

[
Attention(Q,K,V)
================

softmax
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
]

For interviews, understand it step by step.

---

## Step 1: Calculate Q, K, V

Input embedding:

[
X
]

Generate:

[
Q=XW_Q
]

[
K=XW_K
]

[
V=XW_V
]

The weight matrices:

```text
WQ → Query weights
WK → Key weights
WV → Value weights
```

are learned during training.

---

## Step 2: Calculate Attention Scores

[
Score = QK^T
]

This measures the similarity or relevance between tokens.

---

## Step 3: Scale the Scores

[
\frac{QK^T}{\sqrt{d_k}}
]

Why divide by (\sqrt{d_k})?

Because for large dimensions, dot-product values can become large, causing Softmax to become too peaked and potentially making optimization less stable.

---

## Step 4: Apply Softmax

```text
Attention Scores
       ↓
      Softmax
       ↓
Attention Weights
```

Example:

```text
cat   → 0.60
mat   → 0.10
dog   → 0.20
other → 0.10
```

---

## Step 5: Multiply by Values

[
AttentionWeights \times V
]

This produces the contextual representation.

---

# 8. Self-Attention in One Sentence

A strong interview answer:

> **Self-attention allows each token to dynamically determine which other tokens in the sequence are important and combine their information to create a contextual representation.**

---

# 9. Multi-Head Attention

Instead of using only one attention mechanism, Transformers use multiple attention heads.

```text
                Input
                  ↓
       ┌──────────┼──────────┐
       ↓          ↓          ↓
     Head 1     Head 2     Head 3
       ↓          ↓          ↓
       └──────────┼──────────┘
                  ↓
            Concatenate
                  ↓
             Linear Layer
```

Different heads can learn different relationships.

For example:

```text
Head 1 → Syntax
Head 2 → Semantic relation
Head 3 → Long-distance dependency
```

These are intuitions, not guaranteed fixed roles.

Formula:

[
MultiHead(Q,K,V)
================

Concat(head_1,...,head_h)W_O
]

---

# 10. Transformer Encoder

The Encoder converts input tokens into contextual representations.

Architecture:

```text
Input
  ↓
Embedding + Positional Encoding
  ↓
Multi-Head Self-Attention
  ↓
Add & Norm
  ↓
Feed Forward Network
  ↓
Add & Norm
  ↓
Encoder Output
```

This block is repeated multiple times.

---

## Encoder Block

```text
Input
 │
 ▼
Multi-Head Attention
 │
 ▼
Add + Layer Normalization
 │
 ▼
Feed Forward Neural Network
 │
 ▼
Add + Layer Normalization
 │
 ▼
Output
```

### Important components

#### Residual Connection

Conceptually:

[
Output = Input + LayerOutput
]

This helps information and gradients flow through deep networks.

#### Layer Normalization

Normalizes activations within a layer and helps stabilize training.

#### Feed Forward Network

Applied to each token representation.

Typically:

```text
Linear
 ↓
Activation
 ↓
Linear
```

---

# 11. Encoder-Only Transformer

In an **Encoder-only architecture**, we use only the Transformer Encoder.

```text
Input Text
     ↓
Encoder
     ↓
Contextual Embeddings
     ↓
Classification / Prediction
```

The encoder can typically use context from both directions.

Example:

```text
The bank of the river
```

The representation of:

```text
bank
```

uses:

```text
Left Context  +  Right Context
```

---

## Main Use Cases

* Text classification
* Sentiment analysis
* Named Entity Recognition
* Question answering
* Semantic search
* Embeddings

### Famous Encoder-Only Models

* BERT
* RoBERTa
* DistilBERT

---

# 12. Transformer Decoder

The Decoder generates output tokens.

Architecture:

```text
Previous Output
      ↓
Embedding + Positional Encoding
      ↓
Masked Multi-Head Self-Attention
      ↓
Add & Norm
      ↓
Cross-Attention
      ↓
Add & Norm
      ↓
Feed Forward Network
      ↓
Add & Norm
      ↓
Next Token Prediction
```

---

# 13. What is Masked Self-Attention?

When generating text, the model should not see future tokens.

Example:

```text
I love Deep Learning
```

When predicting:

```text
Deep
```

The model should not see:

```text
Learning
```

So a mask is applied.

```text
Position 1 → Can see: 1
Position 2 → Can see: 1, 2
Position 3 → Can see: 1, 2, 3
Position 4 → Can see: 1, 2, 3, 4
```

This is also called:

* Causal Attention
* Autoregressive Attention

---

# 14. Decoder-Only Transformer

A Decoder-only model uses stacked Transformer Decoder blocks, primarily with **causal/masked self-attention**, to predict the next token.

```text
Input Prompt
      ↓
Masked Self-Attention
      ↓
Transformer Blocks
      ↓
Next Token Prediction
```

Example:

```text
I am learning
```

Predict:

```text
Transformers
```

Then:

```text
I am learning Transformers
```

Predict the next token again.

This is called **autoregressive generation**.

---

# 15. Encoder-Decoder Transformer

The original Transformer uses both.

```text
Input Sequence
       ↓
     Encoder
       ↓
Contextual Representation
       ↓
     Decoder
       ↓
Output Sequence
```

Example:

```text
English
   ↓
Encoder
   ↓
Context
   ↓
Decoder
   ↓
French
```

The Decoder uses:

1. Masked Self-Attention
2. Cross-Attention

---

# 16. What is Cross-Attention?

Cross-attention allows the Decoder to attend to Encoder outputs.

```text
Encoder Output
       ↓
Keys + Values
       ↑
      Query
Decoder State
```

Simple interview answer:

> **In cross-attention, the decoder uses its current representation as Query and attends to the encoder representations, which provide Keys and Values.**

---

# 17. Three Main Transformer Architectures

This is extremely important.

| Architecture    | Attention                        | Examples      | Main Use             |
| --------------- | -------------------------------- | ------------- | -------------------- |
| Encoder-only    | Bidirectional self-attention     | BERT, RoBERTa | Understanding        |
| Decoder-only    | Causal self-attention            | GPT           | Generation           |
| Encoder-Decoder | Self-attention + Cross-attention | T5            | Sequence-to-sequence |

Remember:

```text
Encoder-only
      ↓
Understand

Decoder-only
      ↓
Generate

Encoder-Decoder
      ↓
Transform Input → Output
```

---

# 18. BERT

## Full Form

**Bidirectional Encoder Representations from Transformers**

BERT is an **Encoder-only Transformer**.

Architecture:

```text
Input
  ↓
BERT Encoder
  ↓
Contextual Representations
  ↓
Task-Specific Head
```

---

## Why is BERT Special?

BERT learns from both directions.

Example:

```text
Left Context ← bank → Right Context
```

This helps it understand context.

---

## BERT Training

The original BERT was trained using:

### 1. Masked Language Modeling (MLM)

Some tokens are masked.

Example:

```text
I love [MASK] Learning
```

The model predicts:

```text
Deep
```

---

### 2. Next Sentence Prediction (NSP)

The model was trained to predict whether two sentences are logically consecutive in the training data.

Example:

```text
Sentence A:
I love AI.

Sentence B:
I am learning Machine Learning.
```

Predict:

```text
IsNext / NotNext
```

---

## BERT Use Cases

* Text classification
* Sentiment analysis
* Question answering
* NER
* Semantic similarity

### Interview Answer

> **BERT is an encoder-only Transformer pretrained with masked language modeling and originally next sentence prediction. It learns bidirectional contextual representations and is commonly fine-tuned for language understanding tasks.**

---

# 19. GPT

## Full Form

**Generative Pre-trained Transformer**

GPT is a **Decoder-only Transformer**.

Architecture:

```text
Input
 ↓
Token Embedding
 ↓
Positional Information
 ↓
Masked Transformer Blocks
 ↓
Next Token Prediction
```

---

## GPT Training Objective

GPT uses:

```text
Next Token Prediction
```

Example:

```text
I am learning
```

Predict:

```text
AI
```

Then:

```text
I am learning AI
```

Predict the next token.

This is **autoregressive generation**.

---

## GPT Uses

* Chatbots
* Text generation
* Code generation
* Summarization
* Question answering
* AI assistants

### Interview Answer

> **GPT is a decoder-only Transformer trained using an autoregressive next-token prediction objective. Causal masking prevents the model from accessing future tokens during generation.**

---

# 20. BERT vs GPT

| Feature        | BERT                | GPT                   |
| -------------- | ------------------- | --------------------- |
| Architecture   | Encoder-only        | Decoder-only          |
| Attention      | Bidirectional       | Causal                |
| Main Objective | MLM                 | Next-token prediction |
| Main Strength  | Understanding       | Generation            |
| Example Tasks  | Classification, NER | Text/code generation  |

### Easy way to remember

```text
BERT → Understand

GPT → Generate
```

---

# 21. RoBERTa

RoBERTa stands for:

**Robustly Optimized BERT Pretraining Approach**

It is essentially an improved training approach for a BERT-style encoder model.

RoBERTa retains the **Encoder-only Transformer architecture** but changes aspects of pretraining.

Key differences from original BERT include:

### 1. No NSP Objective

RoBERTa removes Next Sentence Prediction.

### 2. Dynamic Masking

Instead of using one fixed masking pattern, masking can vary during training.

### 3. More Pretraining Optimization

RoBERTa was trained with changes such as:

* More data
* Larger training batches
* Longer training
* Optimized training choices

### Interview Answer

> **RoBERTa keeps the BERT encoder architecture but improves the pretraining recipe. It removes the NSP objective and uses dynamic masking along with more extensive pretraining.**

---

# 22. BERT vs RoBERTa

| Feature         | BERT                                | RoBERTa                    |
| --------------- | ----------------------------------- | -------------------------- |
| Architecture    | Encoder-only                        | Encoder-only               |
| MLM             | Yes                                 | Yes                        |
| NSP             | Yes, original pretraining           | Removed                    |
| Masking         | Original fixed preprocessing scheme | Dynamic masking            |
| Main Difference | Original BERT recipe                | Optimized BERT pretraining |

Important:

> **RoBERTa is not a fundamentally new Transformer architecture. It is primarily an improved pretraining approach built on a BERT-style encoder architecture.**

---

# 23. T5

## Full Form

**Text-To-Text Transfer Transformer**

T5 uses an **Encoder-Decoder architecture**.

The main idea:

> Every NLP task is converted into a text-to-text problem.

---

## Example: Translation

```text
translate English to French:
Hello
```

Output:

```text
Bonjour
```

---

## Example: Summarization

Input:

```text
summarize:
Long article here...
```

Output:

```text
Short summary
```

---

## Example: Classification

Input:

```text
sentiment:
This movie was amazing
```

Output:

```text
positive
```

---

## T5 Architecture

```text
Input Text
     ↓
Encoder
     ↓
Contextual Representation
     ↓
Decoder
     ↓
Generated Text
```

---

# 24. Why T5 is Important?

Traditional NLP models may use different architectures for different tasks.

T5 uses one unified format:

```text
Input Text → Output Text
```

Examples:

```text
Translation:
English → French

Summarization:
Long Text → Short Text

Classification:
Review → Positive

Question Answering:
Question + Context → Answer
```

---

# 25. T5 Interview Answer

> **T5 is an encoder-decoder Transformer that frames all NLP tasks as text-to-text problems. The input task is expressed as text, and the model generates the desired output as text.**

---

# 26. BERT vs GPT vs RoBERTa vs T5

| Model   | Architecture    | Attention Pattern                          | Main Objective / Use            |
| ------- | --------------- | ------------------------------------------ | ------------------------------- |
| BERT    | Encoder-only    | Bidirectional                              | Language understanding          |
| RoBERTa | Encoder-only    | Bidirectional                              | Improved BERT-style pretraining |
| GPT     | Decoder-only    | Causal                                     | Text generation                 |
| T5      | Encoder-Decoder | Encoder + causal decoder + cross-attention | Text-to-text tasks              |

---

# 27. Complete Transformer Family

```text
                     TRANSFORMER
                          │
          ┌───────────────┼───────────────┐
          │               │               │
          ▼               ▼               ▼

     Encoder-only     Decoder-only    Encoder-Decoder

          │               │               │

          ▼               ▼               ▼

        BERT             GPT              T5
          │
          ▼
       RoBERTa
```

---

# 28. Training vs Inference

## Training

The model learns parameters by minimizing a loss.

For language models:

```text
Input
 ↓
Transformer
 ↓
Prediction
 ↓
Compare with Actual Token
 ↓
Calculate Cross-Entropy Loss
 ↓
Backpropagation
 ↓
Update Parameters
```

---

## Inference

For autoregressive models like GPT:

```text
Prompt
  ↓
Predict Next Token
  ↓
Append Token
  ↓
Predict Next Token
  ↓
Repeat
```

---

# 29. Important Transformer Terms

## Tokenization

Converting text into tokens.

```text
"I love AI"
```

Possible representation:

```text
[101, 2053, 2293, 9932, 102]
```

Modern tokenizers often use subword tokenization.

---

## Embedding

Converts token IDs into dense vectors.

```text
Token ID
   ↓
Embedding Layer
   ↓
Dense Vector
```

---

## Contextual Embedding

Unlike traditional Word2Vec or GloVe embeddings, Transformer representations are context-dependent.

Example:

```text
bank
```

In:

```text
river bank
```

and:

```text
bank account
```

the contextual representation can differ.

---

## Context Window

The maximum amount of token context the model can process at once.

---

## Parameters

Learnable values in the neural network.

Examples:

```text
Weights
Biases
Attention Projection Matrices
Feed Forward Network Weights
```

---

# 30. Important Limitations of Transformers

## 1. Attention Complexity

Standard self-attention has roughly quadratic complexity with sequence length:

[
O(n^2)
]

because every token can interact with every other token.

For long sequences, this can become expensive in:

* Compute
* Memory

---

## 2. Data Requirements

Large Transformer models often require significant data and compute to train effectively.

---

## 3. Computational Cost

Large models can require:

* GPUs/TPUs
* Large memory
* Distributed training

---

# 31. Most Asked Transformer Interview Questions

## Q1. Why are Transformers better than RNNs?

> Transformers can directly model relationships between distant tokens using attention and allow much more parallel computation during training. RNNs process sequences step by step, creating a sequential bottleneck.

---

## Q2. What is self-attention?

> Self-attention allows each token to calculate how much importance to assign to other tokens in the same sequence and use that information to build a contextual representation.

---

## Q3. Explain Q, K, and V.

> Query represents what a token is looking for, Key represents what information a token offers for matching, and Value contains the information aggregated according to the attention weights.

---

## Q4. Why divide by (\sqrt{d_k})?

> Scaling prevents dot products from becoming too large as key dimensionality increases, helping Softmax remain numerically and optimization-wise well behaved.

---

## Q5. Why Multi-Head Attention?

> Multiple heads allow the model to learn different types of token relationships in different learned representation subspaces.

---

## Q6. Why do we need positional encoding?

> Self-attention alone is permutation-invariant with respect to token ordering, so positional information is added to help the model distinguish different token positions.

---

## Q7. Encoder vs Decoder?

> The encoder builds contextual representations of the input, while the decoder generates output autoregressively using masked self-attention. In encoder-decoder models, the decoder also uses cross-attention over encoder outputs.

---

## Q8. What is causal masking?

> Causal masking prevents a token from attending to future positions, ensuring autoregressive models predict the next token without accessing future tokens.

---

## Q9. BERT vs GPT?

> BERT is encoder-only and optimized for bidirectional language understanding, while GPT is decoder-only and trained autoregressively for next-token generation.

---

## Q10. BERT vs RoBERTa?

> Both are encoder-based. RoBERTa improves the BERT pretraining approach by removing NSP, using dynamic masking, and scaling/optimizing pretraining.

---

## Q11. What is T5?

> T5 is an encoder-decoder Transformer that represents NLP tasks in a unified text-to-text format.

---

# 32. 1-Minute Interview Revision

> **Transformers were introduced to overcome the sequential processing limitations of RNNs. Their core mechanism is self-attention, where each token uses Query, Key, and Value representations to determine relationships with other tokens. Multi-head attention allows multiple attention patterns to be learned. Encoder-only models such as BERT and RoBERTa are mainly used for language understanding, decoder-only models such as GPT are designed for autoregressive generation, and encoder-decoder models such as T5 are suited for sequence-to-sequence and text-to-text tasks.**

---

# 33. Final Cheat Sheet

```text
TRANSFORMER
│
├── Core Components
│   ├── Token Embedding
│   ├── Positional Information
│   ├── Self-Attention
│   ├── Q, K, V
│   ├── Multi-Head Attention
│   ├── Feed Forward Network
│   ├── Residual Connections
│   └── Layer Normalization
│
├── Encoder-only
│   │
│   ├── BERT
│   │   ├── MLM
│   │   └── Originally NSP
│   │
│   └── RoBERTa
│       ├── No NSP
│       ├── Dynamic Masking
│       └── Improved Pretraining Recipe
│
├── Decoder-only
│   │
│   └── GPT
│       ├── Causal Masking
│       └── Next Token Prediction
│
└── Encoder-Decoder
    │
    └── T5
        ├── Encoder
        ├── Decoder
        ├── Cross-Attention
        └── Text → Text
```

## Best order for preparation

```text
Transformer Basics
       ↓
Why Transformer over RNN/LSTM
       ↓
Attention
       ↓
Self-Attention
       ↓
Q, K, V
       ↓
Multi-Head Attention
       ↓
Positional Encoding
       ↓
Encoder
       ↓
Decoder + Causal Masking
       ↓
Encoder-Decoder + Cross-Attention
       ↓
BERT → RoBERTa → GPT → T5
```
---
