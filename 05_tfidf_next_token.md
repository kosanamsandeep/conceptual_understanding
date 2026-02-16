# TF-IDF, Next-Word Prediction, and Context Effect

## What TF-IDF is used for
TF-IDF is a classical text representation used for:
- document ranking in search
- keyword extraction
- baseline text classification
- sparse retrieval before dense embeddings

## Why TF-IDF is required
Raw word counts treat all words as equally important.  
In real corpora, frequent words ("the", "is", "and") dominate counts but carry low meaning.

TF-IDF downweights common words and upweights distinctive words, making retrieval and ranking more meaningful.

## TF-IDF math

Term frequency for term `t` in doc `d`:
`TF(t,d) = count(t,d) / |d|`

Inverse document frequency:
`IDF(t) = log(N / (1 + df(t)))`

TF-IDF weight:
`w(t,d) = TF(t,d) * IDF(t)`

Interpretation:
- high in a doc
- rare across corpus
- therefore informative

## Advantage over CountVectorizer

CountVectorizer:
- representation: raw counts
- issue: high-frequency corpus terms dominate
- good for: simple baselines, small clean vocabularies

TF-IDF:
- representation: weighted counts
- benefit: suppresses globally frequent low-information terms
- good for: ranking/search/classification with sparse linear models

Mathematically:
- Count vector weight for term `t`: `count(t,d)`
- TF-IDF weight: `count(t,d)` scaled by corpus rarity `IDF(t)`

So TF-IDF usually improves relevance ranking over pure counts.

## Why Word2Vec-like methods were introduced

TF-IDF and CountVectorizer are sparse bag-of-words methods:
- no word order
- no semantic similarity ("car" vs "automobile")
- very high dimensional sparse vectors

Word2Vec introduced dense embeddings that learn semantic geometry from context.

Key idea (skip-gram):
- maximize probability of context words given center word:
`maximize sum_t sum_{c in context(t)} log P(w_c | w_t)`

Benefit over TF-IDF:
- captures semantic similarity and analogies
- low-dimensional dense vectors
- better generalization to synonym-like terms

Tradeoff:
- TF-IDF is transparent and strong for lexical matching.
- Word2Vec is semantic but less interpretable.

## Next-word prediction model
Language modeling objective:
`maximize sum_t log P(x_t | x_<t)`

Cross-entropy loss:
`L = -sum_t log P(target_t | context_t)`

Model learns parameters that increase likelihood of true next token.

## How extra context helps mathematically
Adding context `c` changes conditional distribution:
`P(y | x)` -> `P(y | x, c)`

If `c` is relevant, uncertainty drops (entropy reduces):
`H(Y|X,C) <= H(Y|X)` (ideal case)

## Pseudocode

```text
for each training sequence x:
  for t in 1..len(x):
    p = model(x[:t-1])
    loss += -log p[x[t]]
update_parameters(loss)
```
