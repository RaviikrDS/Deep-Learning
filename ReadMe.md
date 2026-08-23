# Deep Learning for AI/ML Interviews

A structured revision guide covering the most important **Deep Learning concepts, architectures**.
---

## Topics Covered

This repository focuses on the following Deep Learning concepts:

```text
Deep Learning Fundamentals
│
├── Artificial Neural Networks (ANN)
│   ├── Neurons
│   ├── Weights & Bias
│   ├── Activation Functions
│   ├── Forward Propagation
│   ├── Loss Functions
│   └── Backpropagation
│
├── Sequential Models
│   ├── RNN
│   ├── LSTM
│   ├── Bi-LSTM
│   └── GRU
│
├── Transformers
│   ├── Attention
│   ├── Self-Attention
│   ├── Query, Key, Value
│   ├── Multi-Head Attention
│   ├── Positional Encoding
│   ├── Encoder
│   ├── Decoder
│   ├── Encoder-Decoder
│   ├── BERT
│   ├── RoBERTa
│   ├── GPT
│   └── T5
│
└── Computer Vision
    ├── CNN
    ├── Transfer Learning
    ├── Fine-Tuning
    ├── LeNet
    ├── AlexNet
    ├── VGG16
    ├── ResNet
    └── EfficientNet
```

---

# 1. Deep Learning Fundamentals

Deep Learning is a subset of Machine Learning that uses **neural networks with multiple layers** to learn complex patterns from data.

## Basic Flow

```text
Input
  ↓
Neural Network
  ↓
Feature Learning
  ↓
Prediction
  ↓
Loss Calculation
  ↓
Backpropagation
  ↓
Weight Update
```

---

## Artificial Neural Network (ANN)

An ANN consists of interconnected neurons organized into layers.

```text
Input Layer
     ↓
Hidden Layer(s)
     ↓
Output Layer
```

Each neuron performs:

[
Z = WX + b
]

Then applies an activation function:

[
A = f(Z)
]

### Important Components

* Input Layer
* Hidden Layer
* Output Layer
* Weights
* Bias
* Activation Function
* Loss Function
* Optimizer
* Backpropagation

---

## Activation Functions

| Activation | Output Range             | Common Usage               |
| ---------- | ------------------------ | -------------------------- |
| ReLU       | `0 to ∞`                 | Hidden layers              |
| Sigmoid    | `0 to 1`                 | Binary classification      |
| Tanh       | `-1 to 1`                | RNN/LSTM/GRU               |
| Softmax    | Probability distribution | Multi-class classification |

---

## Forward Propagation

```text
Input
  ↓
Weighted Sum
  ↓
Activation Function
  ↓
Next Layer
  ↓
Prediction
```

---

## Backpropagation

Backpropagation calculates gradients and updates model parameters to minimize the loss.

[
W_{new}
=======

## W_{old}

\eta
\frac{\partial L}{\partial W}
]

Where:

* (L) = Loss
* (W) = Weight
* (\eta) = Learning Rate

---

# 2. Recurrent Neural Network (RNN)

RNN is designed for **sequential data**.

Examples:

* Text
* Speech
* Time Series
* Sensor Data

Unlike ANN, RNN maintains a hidden state.

```text
x₁ → RNN → h₁
          ↓
x₂ → RNN → h₂
          ↓
x₃ → RNN → h₃
```

The hidden state carries information from previous time steps.

[
h_t = f(W_xx_t + W_hh_{t-1} + b)
]

## Limitation

RNN suffers from:

* Vanishing Gradient
* Exploding Gradient
* Difficulty learning long-term dependencies

This led to **LSTM and GRU**.

---

# 3. LSTM

**Long Short-Term Memory (LSTM)** is an improved RNN architecture designed to better handle long-term dependencies.

## Main Components

```text
Previous Memory
       ↓
Forget Gate
       ↓
Input Gate
       ↓
Cell State Update
       ↓
Output Gate
       ↓
Hidden State
```

### Gates

#### Forget Gate

Determines what information should be removed.

[
f_t = \sigma(W_f[h_{t-1},x_t]+b_f)
]

#### Input Gate

Determines what new information should be stored.

[
i_t = \sigma(W_i[h_{t-1},x_t]+b_i)
]

#### Output Gate

Determines what information should be exposed as output.

[
o_t = \sigma(W_o[h_{t-1},x_t]+b_o)
]

### Key Advantage

LSTM uses a **cell state** and gates to control information flow.

---

# 4. Bi-LSTM

A Bidirectional LSTM processes sequences in both directions.

```text
Forward:

x₁ → x₂ → x₃ → x₄

Backward:

x₁ ← x₂ ← x₃ ← x₄
```

This allows the model to use:

```text
Past Context + Future Context
```

## Applications

* Named Entity Recognition
* POS Tagging
* Text Classification
* Sentiment Analysis

---

# 5. GRU

**Gated Recurrent Unit (GRU)** is a simplified version of LSTM.

It has two main gates:

```text
1. Update Gate
2. Reset Gate
```

Unlike LSTM, GRU does not have a separate cell state.

## Advantages

* Fewer parameters
* Simpler architecture
* Often faster to train

---

## RNN vs LSTM vs GRU

| Model | Memory              | Gates | Long-Term Dependencies |
| ----- | ------------------- | ----- | ---------------------- |
| RNN   | Hidden State        | No    | Poor                   |
| LSTM  | Cell + Hidden State | 3     | Strong                 |
| GRU   | Hidden State        | 2     | Strong                 |

---

# 6. Transformer

Transformers were introduced to overcome limitations of sequential architectures such as RNNs.

Instead of processing tokens one by one, Transformers use **attention**.

```text
Input Tokens
      ↓
Self-Attention
      ↓
Contextual Representation
      ↓
Output
```

---

## Self-Attention

Self-attention allows each token to determine which other tokens are important.

The core formula:

[
Attention(Q,K,V)
================

softmax
\left(
\frac{QK^T}{\sqrt{d_k}}
\right)V
]

### Q, K, V

```text
Query → What am I looking for?

Key → What information do I represent?

Value → What information do I provide?
```

---

## Multi-Head Attention

Multiple attention heads learn different relationships.

```text
Input
  ↓
Head 1
Head 2
Head 3
  ↓
Concatenate
  ↓
Linear Layer
```

---

## Positional Encoding

Transformers do not inherently know token order.

Therefore:

```text
Token Embedding
       +
Position Information
       ↓
Transformer Input
```

---

# 7. Transformer Architectures

There are three major Transformer architectures.

```text
Transformer
│
├── Encoder-only
│
├── Decoder-only
│
└── Encoder-Decoder
```

---

## Encoder-Only

Main purpose:

```text
Understand Input
```

Examples:

* BERT
* RoBERTa

Typical tasks:

* Classification
* NER
* Sentiment Analysis
* Semantic Search

---

## Decoder-Only

Main purpose:

```text
Generate Text
```

Example:

* GPT

Uses **causal/masked self-attention**.

```text
Previous Tokens
      ↓
Predict Next Token
      ↓
Repeat
```

---

## Encoder-Decoder

Main purpose:

```text
Input Sequence
      ↓
Encoder
      ↓
Context
      ↓
Decoder
      ↓
Output Sequence
```

Example:

* T5

Common tasks:

* Translation
* Summarization
* Text-to-Text Generation

---

# 8. BERT

**Bidirectional Encoder Representations from Transformers**

Architecture:

```text
Encoder-only Transformer
```

Original pretraining objectives:

* Masked Language Modeling (MLM)
* Next Sentence Prediction (NSP)

Example:

```text
I love [MASK] Learning
```

Prediction:

```text
Deep
```

### Use Cases

* Text Classification
* NER
* Question Answering
* Semantic Similarity

---

# 9. GPT

**Generative Pre-trained Transformer**

Architecture:

```text
Decoder-only Transformer
```

Training objective:

```text
Next Token Prediction
```

Example:

```text
I am learning
      ↓
Predict
      ↓
AI
```

Uses:

* Causal Masking
* Autoregressive Generation

---

# 10. RoBERTa

**Robustly Optimized BERT Pretraining Approach**

RoBERTa is a BERT-style **Encoder-only Transformer** with an improved pretraining approach.

Key differences:

* Removes NSP
* Uses dynamic masking
* Uses larger-scale and optimized pretraining

```text
BERT
  ↓
Improved Training Strategy
  ↓
RoBERTa
```

---

# 11. T5

**Text-To-Text Transfer Transformer**

Architecture:

```text
Encoder
   ↓
Decoder
```

T5 converts NLP tasks into a unified:

```text
Text → Text
```

Examples:

```text
Translation:

English → French


Summarization:

Long Text → Summary


Classification:

Review → Positive
```

---

# 12. CNN

**Convolutional Neural Networks (CNNs)** are mainly designed for image and spatial data.

```text
Image
  ↓
Convolution
  ↓
Feature Map
  ↓
Activation
  ↓
Pooling
  ↓
Feature Extraction
  ↓
Classifier
```

CNN learns hierarchical features.

```text
Edges
  ↓
Textures
  ↓
Shapes
  ↓
Object Parts
  ↓
Complete Object
```

---

## Convolution

A filter or kernel moves across an image.

```text
Input Image
      ×
Filter / Kernel
      ↓
Feature Map
```

Filters are learnable parameters.

---

## Important CNN Concepts

### Filter / Kernel

Detects patterns such as:

* Edges
* Corners
* Textures

### Feature Map

Output produced after convolution.

### Stride

Number of pixels the filter moves.

### Padding

Adds values around image borders to control output dimensions.

### Pooling

Reduces spatial dimensions.

Types:

* Max Pooling
* Average Pooling

---

# 13. CNN Architecture Evolution

```text
LeNet
  ↓
AlexNet
  ↓
VGG16
  ↓
ResNet
  ↓
EfficientNet
```

---

## LeNet

One of the earliest successful CNN architectures.

Main application:

```text
Handwritten Digit Recognition
```

Architecture:

```text
Input
 ↓
Conv
 ↓
Pooling
 ↓
Conv
 ↓
Pooling
 ↓
Fully Connected Layers
 ↓
Output
```

---

## AlexNet

Major CNN breakthrough.

Key ideas:

* Deeper CNN
* ReLU
* Dropout
* Data Augmentation
* GPU Training

---

## VGG16

Main idea:

```text
Stack Small 3 × 3 Convolutions
```

Advantages:

* Simple
* Uniform architecture
* Strong baseline

Limitation:

* Large number of parameters

---

## ResNet

ResNet introduced:

```text
Residual / Skip Connections
```

Instead of learning:

[
H(x)
]

The network learns:

[
F(x)=H(x)-x
]

Then:

[
H(x)=F(x)+x
]

Architecture:

```text
Input x
   │
   ├──────────────┐
   │              │
Conv → ReLU → Conv
   │              │
   └──── Add ─────┘
          ↓
        Output
```

### Why ResNet?

Skip connections improve gradient flow and make very deep networks easier to optimize.

---

## EfficientNet

EfficientNet uses **compound scaling**.

Instead of scaling only one dimension, it scales:

```text
Depth
  +
Width
  +
Resolution
```

This provides a strong efficiency-performance tradeoff.

---

# 14. Transfer Learning

Transfer Learning means reusing knowledge from a pretrained model.

Example:

```text
ImageNet
    ↓
Pretrained Model
    ↓
Replace Classification Head
    ↓
Train on Custom Dataset
```

Common pretrained models:

* VGG
* ResNet
* EfficientNet

---

# 15. Fine-Tuning

Fine-tuning means continuing training of some pretrained layers on a target dataset.

Typical approach:

```text
Step 1:
Load Pretrained Model

Step 2:
Freeze Backbone

Step 3:
Train New Classification Head

Step 4:
Unfreeze Selected Layers

Step 5:
Train with Smaller Learning Rate
```

---

## Transfer Learning vs Fine-Tuning

| Feature          | Feature Extraction | Fine-Tuning            |
| ---------------- | ------------------ | ---------------------- |
| Pretrained Model | Yes                | Yes                    |
| Base Layers      | Frozen             | Some Unfrozen          |
| Training         | New Head           | Head + Selected Layers |
| Compute          | Lower              | Higher                 |
| Adaptation       | Lower              | Higher                 |

---

# 16. Important Deep Learning Concepts

## Loss Functions

### Regression

```text
Mean Squared Error
```

### Binary Classification

```text
Binary Cross Entropy
```

### Multi-Class Classification

```text
Categorical Cross Entropy
```

---

## Optimizers

Common optimizers:

* SGD
* SGD with Momentum
* RMSProp
* Adam

### Most common interview answer

> Adam combines ideas from momentum and adaptive learning-rate methods.

---

## Overfitting

Overfitting occurs when:

```text
Training Performance → High

Validation Performance → Low
```

Solutions:

* Dropout
* Regularization
* Early Stopping
* Data Augmentation
* More Training Data
* Batch Normalization where appropriate

---

# 17. Complete Deep Learning Roadmap

```text
Deep Learning Fundamentals
        ↓
ANN
        ↓
Forward Propagation
        ↓
Loss Function
        ↓
Backpropagation
        ↓
Activation Functions
        ↓
Optimizers
        ↓
RNN
        ↓
LSTM
        ↓
Bi-LSTM
        ↓
GRU
        ↓
Attention
        ↓
Transformer
        ↓
Encoder / Decoder
        ↓
BERT / GPT / RoBERTa / T5
        ↓
CNN
        ↓
LeNet
        ↓
AlexNet
        ↓
VGG16
        ↓
ResNet
        ↓
EfficientNet
        ↓
Transfer Learning
        ↓
Fine-Tuning
```

---

# 18. Model Comparison

| Model       | Main Purpose                 | Key Idea                      |
| ----------- | ---------------------------- | ----------------------------- |
| ANN         | General learning             | Fully connected layers        |
| RNN         | Sequential data              | Hidden state                  |
| LSTM        | Long sequences               | Cell state + gates            |
| Bi-LSTM     | Context from both directions | Forward + backward processing |
| GRU         | Efficient sequence modeling  | Update + reset gates          |
| CNN         | Images/spatial data          | Convolution                   |
| Transformer | Context modeling             | Self-attention                |
| BERT        | Language understanding       | Encoder-only                  |
| GPT         | Text generation              | Decoder-only                  |
| RoBERTa     | Improved BERT pretraining    | Encoder-only                  |
| T5          | Text-to-text tasks           | Encoder-decoder               |

---

# 19. Most Important Interview Questions

## Deep Learning Fundamentals

* What is the difference between AI, ML, and Deep Learning?
* What is a neural network?
* What are weights and biases?
* What is forward propagation?
* What is backpropagation?
* What is gradient descent?
* What is vanishing gradient?
* What is exploding gradient?
* What are activation functions?
* What is dropout?
* What is batch normalization?
* How do you handle overfitting?

---

## RNN / LSTM / GRU

* Why do we need RNN?
* What is a hidden state?
* What is BPTT?
* Why does RNN suffer from vanishing gradients?
* How does LSTM solve long-term dependency problems?
* What are the gates in LSTM?
* What is the difference between LSTM and GRU?
* When would you use Bi-LSTM?

---

## Transformers

* Why are Transformers better suited for parallel training than RNNs?
* What is self-attention?
* Explain Query, Key, and Value.
* Why do we divide by (\sqrt{d_k})?
* What is multi-head attention?
* Why do we need positional encoding?
* What is causal masking?
* Encoder vs Decoder?
* BERT vs GPT?
* BERT vs RoBERTa?
* What is T5?

---

## CNN

* Why use CNN instead of ANN for images?
* What is convolution?
* What is a filter?
* What is a feature map?
* What is stride?
* What is padding?
* What is pooling?
* What are skip connections?
* Why was ResNet introduced?
* What is EfficientNet?
* What is transfer learning?
* What is fine-tuning?

---

# 20. Quick Interview Revision

```text
ANN
│
├── Input → Hidden Layers → Output
├── Forward Propagation
├── Loss
└── Backpropagation

RNN
│
├── Sequential Data
├── Hidden State
└── Vanishing Gradient

LSTM
│
├── Forget Gate
├── Input Gate
├── Output Gate
└── Cell State

GRU
│
├── Update Gate
├── Reset Gate
└── Fewer Parameters

Transformer
│
├── Self-Attention
├── Q, K, V
├── Multi-Head Attention
├── Encoder
└── Decoder

BERT → Encoder-only → Understanding
GPT → Decoder-only → Generation
RoBERTa → Optimized BERT pretraining
T5 → Encoder-Decoder → Text-to-Text

CNN
│
├── Convolution
├── Feature Maps
├── Pooling
└── Hierarchical Features

LeNet → Early CNN
AlexNet → Deep CNN breakthrough
VGG16 → Stacked 3×3 convolutions
ResNet → Skip connections
EfficientNet → Compound scaling

Transfer Learning → Reuse pretrained knowledge
Fine-Tuning → Adapt pretrained layers
```

---

# 🎯 Final 1-Minute Deep Learning Summary

> Deep Learning uses multi-layer neural networks to learn complex patterns from data. ANN forms the foundation using neurons, activation functions, forward propagation, loss functions, and backpropagation. RNNs extend neural networks to sequential data but struggle with long-term dependencies, which led to LSTM and GRU. Transformers use self-attention to model relationships between tokens and form the basis of models such as BERT, GPT, RoBERTa, and T5. CNNs are designed for spatial data and have evolved from LeNet and AlexNet to VGG, ResNet, and EfficientNet. In practical computer vision applications, pretrained models are commonly reused through transfer learning and adapted through fine-tuning.

---

## 📚 Recommended Repository Structure

```text
Deep-Learning/
│
├── README.md
│
├── 01-ANN/
│   └── ann_notes.md
│
├── 02-RNN/
│   └── rnn_notes.md
│
├── 03-LSTM/
│   └── lstm_notes.md
│
├── 04-BiLSTM/
│   └── bilstm_notes.md
│
├── 05-GRU/
│   └── gru_notes.md
│
├── 06-Transformers/
│   ├── transformer_notes.md
│   ├── bert.md
│   ├── gpt.md
│   ├── roberta.md
│   └── t5.md
│
├── 07-CNN/
│   ├── cnn_notes.md
│   ├── lenet.md
│   ├── alexnet.md
│   ├── vgg16.md
│   ├── resnet.md
│   └── efficientnet.md
│
├── 08-Transfer-Learning/
│   └── transfer_learning.md
│
├── 09-Fine-Tuning/
│   └── fine_tuning.md
│
└── interview_questions/
    └── deep_learning_questions.md
```

---

## ⭐ Key Takeaway

The most important Deep Learning story to remember for interviews is:

```text
ANN
 ↓
RNN
 ↓
Vanishing Gradient Problem
 ↓
LSTM / GRU
 ↓
Attention
 ↓
Transformer
 ↓
BERT / GPT / T5

AND

ANN limitations for images
 ↓
CNN
 ↓
LeNet
 ↓
AlexNet
 ↓
VGG16
 ↓
ResNet
 ↓
EfficientNet
 ↓
Transfer Learning + Fine-Tuning
```
---