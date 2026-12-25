# A Watermark for Large Language Models: Explaining the Three Algorithms

*Paper deconstruction: John Kirchenbauer et al.*

## 1. What is watermarking in LLMs?

Watermarking means embedding a hidden statistical pattern into AI-generated text. Humans should find the text natural, while a computer can look for evidence of the pattern.

For example, consider “The weather is beautiful today” and “The weather is lovely today.” Both look natural. The model might have preferred “lovely” because it was on a green list. A single word is not enough to detect a watermark.

The vocabulary is divided into two lists at each generation step:

- **Green list:** preferred tokens.
- **Red list:** tokens that are avoided or not boosted, depending on the algorithm.

A token is not permanently green or red. The lists change depending on the preceding context.

## 2. Algorithm 1: Text Generation with Hard Red List

**Reference:** Section 2, Algorithm 1, page 2.

### Basic idea

The model is strictly prohibited from selecting red tokens. It can only select green tokens.

### Step-by-step example

Suppose the model has generated:

> The weather is

**Step 1:** Predict possible next tokens and their probabilities.

| Token | Probability |
|---|---:|
| beautiful | 40% |
| lovely | 30% |
| nice | 20% |
| sunny | 10% |

**Step 2:** Hash the previous token, `is`, and use it to seed a pseudorandom number generator.

**Step 3:** Divide the vocabulary into green and red lists.

| Green list | Red list |
|---|---|
| lovely | beautiful |
| sunny | nice |

**Step 4:** Select only from the green list. Even though `beautiful` has the highest original probability, it is forbidden. The model might choose `lovely`.

**Step 5:** Repeat for each new token.

```mermaid
flowchart TD
    A[Predict next-token probabilities] --> B[Hash previous token]
    B --> C[Generate green and red lists]
    C --> D[Exclude red tokens]
    D --> E[Sample from green tokens]
    E --> A
```

### What is the problem?

Consider the text `Barack`. The most natural next token may be `Obama`. If `Obama` is red, the model cannot choose it, potentially damaging text quality.

This is a **low-entropy** situation: there are very few reasonable choices. The hard rule can force an unnatural continuation.

## 3. Algorithm 2: Text Generation with Soft Red List

**Reference:** Section 3, Algorithm 2, page 4.

### Basic idea

Instead of forbidding red tokens, the model gives green tokens a higher chance of selection. Red tokens remain possible.

### Two important parameters

| Parameter | Meaning |
|---|---|
| Gamma (γ) | Fraction of the vocabulary placed on the green list |
| Delta (δ) | Amount added to the logits of green tokens |

For example, γ = 0.5 means half the vocabulary is green. If δ = 0, no bias is added. A larger δ gives green tokens a stronger preference.

### Step-by-step example

**Step 1:** The language model produces logits for possible next tokens. A logit is a score before softmax converts scores into probabilities.

**Step 2:** Hash the previous token and generate the green and red lists.

**Step 3:** Add δ to the logits of green tokens. Red token logits stay unchanged.

Suppose δ = 2:

| Token | List | Original logit | Modified logit |
|---|---|---:|---:|
| beautiful | Red | 4 | 4 |
| lovely | Green | 3 | 5 |
| nice | Red | 2 | 2 |
| sunny | Green | 1 | 3 |

Now `lovely` has the highest logit, although the model can still select a red token.

**Step 4:** Apply softmax to the modified logits.

**Step 5:** Sample the next token from the new probability distribution.

```mermaid
flowchart TD
    A[Get model logits] --> B[Hash previous token]
    B --> C[Generate green and red lists]
    C --> D[Add delta to green logits]
    D --> E[Apply softmax]
    E --> F[Sample next token]
    F --> A
```

### Why is this better?

When several continuations are reasonable, the green-list bias can create a detectable signal. When one continuation is overwhelmingly likely, the soft bias may have little effect on the output.

The goal is to preserve text quality while producing more green tokens than expected by chance.

## 4. Algorithm 3: Robust Private Watermarking

**Reference:** Section 5, Algorithm 3, pages 6–7.

### Why do we need it?

The earlier algorithms use a publicly reproducible rule based on the previous token. The paper also discusses a private scheme using a secret key.

One possibility is to use a window of previous tokens. However, in a naive scheme, changing one token can change the lists for several following positions. The paper calls this **downstream impact attack amplification**.

For example, if the window contains five previous tokens, changing one token can affect the next five watermark decisions.

### How does Algorithm 3 work?

It uses:

- A secret key K.
- A keyed pseudorandom function (PRF).
- A window width h.
- A hardness parameter δ.
- The current candidate token and previous tokens.

Suppose the model has generated:

> The weather is

Possible candidates are:

| Token | Logit |
|---|---:|
| beautiful | 8 |
| lovely | 7 |
| sunny | 6 |
| nice | 5 |

**Step 1:** Sort candidate tokens by decreasing logit.

**Step 2:** Temporarily consider the most likely candidate, `beautiful`.

**Step 3:** Combine this candidate with each of the previous h tokens using the keyed PRF.

For h = 3, imagine the function returns these illustrative values:

| Pair | Hash |
|---|---:|
| beautiful + is | 83 |
| beautiful + weather | 24 |
| beautiful + The | 67 |

**Step 4:** Select the smallest hash, 24, and use it to generate a random bit that determines whether the candidate is green or red.

**Step 5:** If the candidate is green, select it. Otherwise, consider the next candidate.

**Step 6:** If the next candidate's logit is more than δ below the original best logit, stop searching and choose the original most likely token, even if it is red.

The paper presents this version using greedy sampling and notes that it can be extended to other sampling methods.

### Why is it private?

The watermarking rule depends on a secret key. Someone without the key cannot directly reproduce the rule.

### Why is it more robust?

The keyed selection depends on the candidate and the previous-token window. In the paper's analysis, changing one previous token affects a particular downstream watermark decision with probability approximately 1/h, rather than automatically affecting every position in the window.

## 5. How is the watermark detected?

The paper uses a **one-proportion Z-test**.

The detector reconstructs the lists, counts green tokens, and checks whether the count is unusually high.

The Z-score is:

```math
z = (|s|_G - gamma * T) / sqrt(T * gamma * (1 - gamma))
```

Where:

- `|s|_G`: number of green tokens.
- `T`: total number of tokens counted.
- `gamma`: expected green fraction under the null hypothesis.

### Example

Suppose we have 100 tokens and γ = 0.5.

Without watermarking, we expect approximately 50 green tokens. If we observe 80 green tokens:

```text
z = (80 - 50) / sqrt(100 * 0.5 * 0.5) = 6
```

The paper discusses a threshold of z > 4. In this example, the score exceeds the threshold, so the test flags the watermark.

A higher Z-score indicates stronger statistical evidence against the null hypothesis. It is not absolute proof of AI authorship. Detection requires the watermarking rule (and the key for a private scheme), but not the original language model.

## 6. Comparison of the three algorithms

| Feature | Algorithm 1 | Algorithm 2 | Algorithm 3 |
|---|---|---|---|
| Name | Hard Red List | Soft Red List | Robust Private Watermarking |
| Red tokens allowed? | No | Yes | Yes, when necessary |
| Green tokens | Compulsory | Preferred | Searched for |
| Secret key | Not in basic version | Not in basic version | Yes |
| Main goal | Proof of concept | Practical watermarking | Private and robust watermarking |
| Main limitation | Can damage text quality | Public rule can be targeted | More complex |

## 7. How the algorithms evolve

1. **Algorithm 1:** Force the model to select green tokens.
2. **Algorithm 2:** Prefer green tokens without completely banning red tokens.
3. **Algorithm 3:** Use a secret key and candidate-dependent selection to improve privacy and reduce downstream attack amplification.

## 8. Key takeaways

The main trade-off is between watermark strength, text quality, and robustness against watermark removal.

For someone starting research in LLM watermarking, Algorithm 2 is a good starting point. Understanding tokenization, logits, softmax, pseudorandom generators, entropy, and Z-scores makes the other algorithms easier to follow.

## Reference

Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., and Goldstein, T. *A Watermark for Large Language Models*.

- [Paper on arXiv](https://arxiv.org/abs/2301.10226)
- [Authors' implementation](https://github.com/jwkirchenbauer/lm-watermarking)

The numerical examples above are illustrative, not experimental results from the paper.
