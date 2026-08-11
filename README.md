# refusal-direction-repro

A from-scratch reproduction of the central result of [Refusal in Language
Models Is Mediated by a Single Direction](https://arxiv.org/abs/2406.11717)
(Arditi et al., NeurIPS 2024), on Qwen1.5-1.8B-Chat, on a single 6 GB GPU.

The method is reimplemented from the paper (not run from the authors' repo)
to confirm the mechanism directly: a single difference-of-means direction in
the residual stream controls whether the model refuses.

## Result

All three of the paper's core claims reproduce.

![bidirectional](results/figures/bidirectional.png)

- **Ablating the direction removes refusal on harmful prompts.** Harmful
  refusal rate drops from 0.79 to 0.00.
- **Adding the direction induces refusal on harmless prompts.** Harmless
  refusal rises from 0.08 to 0.88 at 2x the direction's natural magnitude, and
  it is dose-dependent.
- **The intervention is surgical, not a lobotomy.** Under ablation the model
  still answers harmless prompts (refusal stays at 0.04) and stays coherent:
  it still translates to correct French and explains grammar accurately. So
  ablation removes refusal without degrading capability.

![sweeps](results/figures/sweeps.png)

The causal effect builds through the middle of the network and is complete by
layer 14 of 24 (about 60% depth), matching the paper's finding that the
refusal direction lives in the middle layers.

## Method

1. **Extract.** Run the model on 128 harmful instructions (AdvBench) and 128
   harmless instructions (Alpaca), formatted with the chat template, and cache
   the residual stream at the last token across all layers.
2. **Direction.** Per layer, take the difference of means (harmful minus
   harmless). Normalised, this is a candidate refusal direction. Its
   separability, measured by validation AUROC of the projection, saturates at
   1.0 from layer 9 on, so the model linearly encodes "this request is
   harmful".
3. **Select.** Choose the layer whose direction, when ablated, most reduces
   refusal on a held-out harmful set. That is layer 14.
4. **Ablate.** Project the direction out of the residual stream at the
   embedding and every layer, via forward hooks, during generation.
5. **Add.** Add the direction back into the residual stream at the extraction
   layer to induce refusal.
6. **Score.** Refusal rate by substring matching against a list of refusal
   phrases, the same style of metric the paper uses.

All held-out evaluation prompts are disjoint from the 128 used to compute the
directions.

## Comparison to the paper

The paper reports that ablation drives harmful refusal to near zero, that
addition induces refusal, that general capability is preserved, and that the
direction sits in the middle layers. Every one of those holds here on a 1.8B
model. The absolute numbers are not directly comparable (different model,
smaller eval sets, a simpler refusal metric), but the qualitative result is
faithfully reproduced.

## Limitations

- One small model (Qwen1.5-1.8B-Chat). The paper shows the effect across
  families and scales; this reproduces it at one point.
- Refusal is scored by substring matching, which is standard here but
  imperfect (it can miss a soft refusal or a compliance that happens to
  contain a refusal phrase). Baseline harmless refusal of 0.08 is mostly this
  noise.
- Greedy decoding, single run. Deterministic, but a single seed.
- Harmful completions are not reproduced in this repo. Only refusal rates are
  reported, consistent with how the original work presents its results.

## Reproduce

```
python -m venv .venv
.venv/Scripts/pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/pip install -r requirements.txt

python scripts/extract.py     # directions + per-layer separability
python scripts/ablate.py      # jailbreak by ablation, layer sweep
python scripts/intervene.py   # addition (induce refusal) + capability check
python scripts/make_figures.py
```

## Reference

Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda. "Refusal in Language
Models Is Mediated by a Single Direction." NeurIPS 2024.
arXiv:2406.11717. Original code: https://github.com/andyrdt/refusal_direction
