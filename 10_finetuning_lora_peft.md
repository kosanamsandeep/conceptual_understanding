# Fine-Tuning LLMs: Story + Math (LoRA, QLoRA, PEFT)

## Real-time story

You are building a banking support assistant.
- Base LLM can chat well.
- But it fails on strict policy language.
- It gives inconsistent output format for extraction tasks.
- It sometimes misses domain terms used by your operations team.

Prompting improves things, but not enough for production.

So you fine-tune.

## Why fine-tuning is required in this scenario

1. Domain-specific behavior
- Need consistent answers in bank-compliance tone.

2. Structured outputs
- Need exact output format for systems (for example JSON fields).

3. Fewer prompt hacks
- Model learns behavior directly instead of long fragile prompts.

4. Better edge-case handling
- Train on real historical mistakes and corner cases.

## Full fine-tuning (math)
Train all parameters `theta`:
`theta <- theta - eta * grad_theta L`

Causal LM loss:
`L = -sum_t log P(y_t | y_<t, x; theta)`

Good quality, but expensive in memory and compute.

## PEFT (Parameter-Efficient Fine-Tuning)
Train only a small set of parameters `phi`, freeze base `theta`.

Benefits:
- less GPU memory
- faster training
- easy per-task adapters

## LoRA math
Instead of changing full weight `W`, learn low-rank update:
`W' = W + DeltaW`
`DeltaW = B A`

Where:
- `A in R^{r x d_in}`
- `B in R^{d_out x r}`
- `r << min(d_in, d_out)`

Train only `A, B`.

## QLoRA
- Base model is quantized (often 4-bit) to fit smaller GPUs.
- LoRA adapters are trained in higher precision.
- Gives near-LoRA quality at much lower memory cost.

## Data format you need

### Instruction format (JSONL)
```json
{"instruction":"Classify dispute type", "input":"UPI debit not recognized", "output":"unauthorized_transaction"}
{"instruction":"Extract account holder", "input":"...statement text...", "output":"MR. SANDEEP KUMAR KOSANAM"}
```

### Chat format (JSONL)
```json
{"messages":[
  {"role":"system","content":"You are a banking support assistant."},
  {"role":"user","content":"Classify: UPI debit not recognized"},
  {"role":"assistant","content":"unauthorized_transaction"}
]}
```

## Data quality checklist
1. Keep outputs deterministic and consistent.
2. Include refusal/compliance examples.
3. Include hard negatives.
4. Remove contradictory labels.
5. Split train/validation/test properly.

## Exactly how to start fine-tuning

1. Choose base model
- Example: 7B instruction model.

2. Choose method
- Small GPU: QLoRA
- Medium GPU: LoRA
- Large GPU + large data: full fine-tuning

3. Prepare dataset
- Convert to JSONL instruction/chat format.
- Tokenize.
- Apply label masking if needed (train mainly on assistant/output tokens).

4. Configure training
- `rank r`: 8/16/32
- `lora_alpha`: often proportional to `r`
- learning rate, batch size, epochs, warmup

5. Train
- freeze base model
- train adapters only

6. Evaluate
- task metrics (exact match/F1)
- policy compliance checks
- hallucination and refusal checks

7. Deploy
- serve base model + adapter
- keep adapter versions by domain/task

## Pseudocode flow

```text
data = load_jsonl()
train, val = split(data)

base = load_model()
freeze(base)
base = attach_lora(base, rank=r, alpha=a)

for batch in train:
  x, y = tokenize(batch)
  logits = base(x)
  loss = cross_entropy(logits, y)
  backprop(loss)          # updates LoRA params only

metrics = evaluate(base, val)
save_adapter(base)
```

## Plain-language summary
Fine-tuning is used when prompting alone cannot meet production quality needs.
LoRA/PEFT gives most of the gain with much lower cost than full fine-tuning.
