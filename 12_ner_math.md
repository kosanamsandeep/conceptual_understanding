# Named Entity Recognition (NER): Math

## Task
Assign a label per token, e.g. `B-PER`, `I-PER`, `O`.

## Model pattern
`tokens -> encoder (BiLSTM/Transformer) -> token logits -> decoder`

## Token classification loss
For token `i` with true label `y_i`:
- logits `z_i`
- probs `p_i = softmax(z_i)`
- loss `L_i = -log p_i[y_i]`

Total:
`L = sum_i L_i`

## CRF layer (sequence-aware)
CRF adds transition score between labels:
`score(x,y) = sum_i emission_i(y_i) + sum_i T_{y_{i-1}, y_i}`

Probability:
`P(y|x) = exp(score(x,y)) / sum_{y'} exp(score(x,y'))`

Training maximizes log-likelihood; decoding uses Viterbi.

## Pseudocode

```text
H = encoder(tokens)
emissions = linear(H)
if use_crf:
  loss = -log_crf_likelihood(emissions, gold_tags)
  pred = viterbi_decode(emissions)
else:
  loss = token_cross_entropy(emissions, gold_tags)
  pred = argmax(emissions)
```

