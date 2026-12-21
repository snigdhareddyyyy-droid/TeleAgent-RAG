# Local evaluation protocol

Run from the directory containing `configs/default.yaml` with the project dependencies and local model weights installed.

```bash
python -m src.teleagent_rag.evaluation.paired both
python -m src.teleagent_rag.evaluation.grade data/results/pilot/short_answers.json data/results/pilot/grades.csv
```

The first command writes a fresh run under `data/results/local/`. Use `paired` or `short_answers` instead of `both` for a single suite. The second command checks the saved pilot grades against the stored answers and sources, then recomputes the counts. For fresh grades use the new report and an unused CSV path. Run once to create the form, complete it and run again. Never reuse grades across changed answers or sources.

## Paired multiple choice

- Use the same question parsing and seed-42 shuffle as `training/lora_finetune.py`. That script reserves 500 positions. This does not establish that the published weights or the router never saw these questions.
- Take the first 50 as a random slice. Add eight distinct, purposefully selected questions from the remaining 450 to increase coverage. Keep the 50-question estimate separate from the enriched 58-question pilot. Both are small.
- Before inference, check for positive evidence in `data/faiss_indexes/main_meta.json`. The [scope manifest](../data/evaluation/scope.csv) lists 11 supported items, including three from the random slice. Other rows are outside the confirmed set. Absence from this list does not prove absence of a supporting clause. The separate Standards specifications group uses the original dataset category and includes other releases and IEEE standards.
- Each manifest row gives the original TeleQnA ID, spec and clause or page, zero-based metadata row and a literal evidence fragment. Some extracted section IDs are page numbers. The runner checks the document and fragment before scoring. Within each result, `retrieved` lists metadata row numbers in rank order.
- Both arms use the same loaded 3B NF4 model, LoRA, system prompt, question, options and greedy eight-token cap. Alternate which arm goes first. Only the RAG arm adds context. It uses the expanded dense query, original BM25 query, RRF, 15+5 policy and at most 20 reranker candidates. Below 0.50, widen once without the router reservation. Keep five results and show the first four within 500 characters each. The archived pilot used prefixes; new runs select query-aware contiguous windows. There is no relevance-based switch to closed-book in this comparison.
- A leading in-range number or `Option N:` selects a choice. Invalid responses count as errors. The JSON retains the raw completions. This tests retrieval with a fixed MCQ prompt. Planning, conversation, verification and open-ended generation retries are excluded.
- Wins and losses count questions where only one arm was right, from the RAG perspective. The literal anchor flags diagnose whether a reference fragment survived retrieval and prompt truncation. Equivalent passages can use different wording. Inspect the excerpts before attributing an error to retrieval or generation.

## Short answers

The [25 cases](../data/evaluation/short_answers.csv) are AI-curated from the indexed Rel-17 material. Cases and reference answers were fixed before generation. Several questions share a clause, so treat these as targeted checks. Codex drafted the references and reviewed the answers separately from the runtime verifier. These judgments are unblinded and await validation by a human domain expert.

Each case calls `query(use_memory=False)` with the same request for one short sentence and a numbered citation. The normal graph, similarity verifier, optional planner and three-draft limit remain enabled. Score the returned text independently of the runtime verification flag.

1. **Correct** requires the requested fact, including all requested components, with no material error affecting that fact. Accept equivalent terminology. Score source attribution separately from factual content. A refusal, omission or contradiction fails.
2. **Supported** requires explicit valid `[Source N]` references whose returned source previews support the requested fact. Ancillary details are outside this citation metric. A missing or out-of-range citation, a merely topical match or an excerpt too short to verify the claim fails. Grade this separately from correctness. This strict measure assesses the evidence visible through the public source list. The archived pilot truncated each passage to 200 characters; new ordinary QA runs return the actual prompt excerpts (up to 600 characters) and verify those same excerpts. A full document may contain additional support.
3. Record the reason for each decision. Report counts over all questions, along with how many have valid citation numbers and how many pass both checks. Keep the similarity pass flag for error analysis only.

## Timing

Use wall time from a monotonic clock, after initialization and index preparation. Include the first request, with no separate warm-up. Each MCQ arm is timed separately, including retrieval in the RAG arm. Short answers include all graph retries. Exclude file writes and external grading. Percentiles use NumPy linear interpolation. Small-sample p95 is sensitive to individual slow runs. Hardware load can change results.

## Pilot observations

The [paired run](../data/results/pilot/paired.json) used one loaded model and adapter. An initial parser accepted only bare numbers and rejected option-prefixed output. The saved run repeats the full fixed sample in both conditions with the corrected parser. Of 58 questions, 42 triggered the broader search. Seven of 11 reference fragments appeared in the final five passages and five survived the MCQ prompt budget. The prompt flags were recomputed from the recorded top passages after correcting a reporting bug that cleared context when the baseline ran second. The original predictions and timers are unchanged.

The three confirmed-scope losses had different causes.

| TeleQnA ID | Observation | What to check next |
|---|---|---|
| 1241 | The prompt contained the rule for TRS bit 0 in metadata rows 3554–3555. The question asked about bit 1, explained immediately before them in row 3553. The model answered with the bit 0 rule. | Include adjacent text when a rule crosses a page boundary. |
| 1185 | Row 16521 was ranked first. The definition of maxCBR-Config-r16 starts at character offset 1289, beyond the 500-character cutoff. The model chose 16 instead of 8. | Select a window around the relevant identifier before generation. |
| 3771 | The GERAN glossary row was missing. The completion began spelling the expansion and supplied no option number within eight tokens. | Track output-format errors separately. The ordinary glossary shortcut is outside this MCQ experiment. |

The two in-scope gains were the sidelink physical channel (4933) and the later-ending PDCCH candidate (9001). For 9001 the prompt included the target rule. These comparisons are too small to show a general improvement.

The [short-answer run](../data/results/pilot/short_answers.json) illustrates a separate limitation. All 25 final drafts passed the runtime similarity check, including Q14, which denied that RRCRelease can suspend a connection. The benchmark reference in TS 38.331 clause 6.2.2 explicitly permits suspension. Q15 named E1 correctly but cited source 5, whose preview omitted the evidence available in sources 1 and 2. Q19 and Q20 gave correct clause references in prose, which do not qualify as bracketed source links.

During most of the paired run an earlier interactive TeleAgent session was also loaded. It was closed near the end of that run, before short answers began. The model was already warm from the MCQs when short answers started. No claim about isolated GPU throughput or peak memory is inferred from these timings.

## Model-free context-window audit

```bash
PYTHONPATH=src python -m teleagent_rag.evaluation.context_audit
```

With the existing 25 short-answer reference rows and a fixed 600-character
budget, the prefix exposed 18 reference anchors; query-aware windows exposed
23 (six gains and one loss). Selection uses the question and passage only;
the reference anchor is used solely for measurement. This is an oracle-source
visibility audit, not a retrieval or answer-accuracy benchmark. It does not
establish that the reference passage is retrieved, or that the model uses it.
The archived pilot is unchanged.

## Controlled retrieval ablations

The frozen reference dataset at `data/evaluation/retrieval_reference_cases.json`
contains the 25 pre-existing short-answer questions, section labels from their
linked metadata rows, and literal reference anchors. It is not the archived
60-question synthetic benchmark and the two scores must not be compared as if
they were on the same dataset.

A model-free BM25 baseline uses the existing saved index and metadata:

```bash
PYTHONPATH=src python -m teleagent_rag.evaluation.retrieval_ablation \
  --variants keyword --out data/results/local/keyword.json
```

When the BGE embedding and reranking models and saved router are available,
run all seven variants on that same set (CPU reranking is the default for
Mac compatibility):

```bash
PYTHONPATH=src python -m teleagent_rag.evaluation.retrieval_ablation \
  --out data/results/local/full_ablation.json
```

Use `--questions path/to/frozen.json` for another frozen schema-version-1
dataset. The runner loads no generation model, passes identical raw questions
to every variant, holds per-channel candidate budget and final cutoff fixed,
warms each configuration, and rotates evaluation order. Hybrid still searches
two channels, so its total initial search work differs from single-channel
retrieval. Failed optional component loads stop the experiment rather than
being reported as a working component. Reports include hashes of inputs,
per-question retrieved IDs, section-match Hit@k/MRR, literal anchor coverage
where available, and retrieval-only p50/p95 latency (excluding model loading
and warmup). A literal anchor hit is not exhaustive passage relevance.

| Comparison | Component examined |
|---|---|
| dense / keyword / hybrid | Candidate retrieval strategies |
| hybrid vs hybrid_router | Soft category-aware shortlist |
| hybrid vs hybrid_reranker | Cross-encoder reranking without routing |
| hybrid_router vs hybrid_full | Cross-encoder reranking with soft routing |
| hybrid_reranker / hybrid_full / hybrid_hard | Off / soft / hard routing with the same reranker |

The saved [keyword reference run](../data/results/retrieval_ablation_keyword_reference.json)
obtained section-match Hit@5 20/25 (80%), MRR 0.6813, and literal anchor
Hit@5 20/25. Local latency p50 was approximately 4.39 ms and p95 6.76 ms.
Only BM25 was run against the actual corpus in this experiment. Neural variants
were tested with model-free stubs, not measured with the trained models.

## Frozen claim verification benchmark

`data/evaluation/verification_claims.json` has 12 source excerpts drawn from the
existing short-answer reference rows, each with a manually authored supported,
contradicted and neutral claim plus an explanation of the label. Source
document, section, and exact normalized text are checked against metadata.
Labels apply only to the supplied premise; a true telecom fact can still be
neutral if the premise does not establish it. The cases were constructed
without verifier outputs, but have not been independently reviewed by a second
annotator and are not a representative evaluation.

Run the lexical fallback without ML models:

```bash
PYTHONPATH=src python -m teleagent_rag.evaluation.verification_benchmark \
  --modes lexical --out data/results/local/verification_lexical.json
```

When the required BGE and CPU DeBERTa NLI model weights are available:

```bash
PYTHONPATH=src python -m teleagent_rag.evaluation.verification_benchmark \
  --modes similarity nli --out data/results/local/verification_neural.json
```

The runner uses the same single claim and single premise for every mode,
with no generation, retrieval, or retry. Lexical fallback is labeled separately
from the default BGE embedding verifier; an NLI initialization failure cannot
silently become a lexical comparison. It uses the configured faithfulness
threshold (0.55) and NLI confidence cutoff (0.70), validates that one claim was
checked, rotates mode order and excludes warmup. Reports include binary support
precision, recall, F1, false positive and discovery rates, acceptance by gold
label, paired decision differences, and verification-only p50/p95 latency.
Only NLI additionally reports a three-class confusion matrix and label accuracy.
Rejection of a contradiction as neutral is a correct binary support decision
but an incorrect NLI label.

The recorded [lexical reference run](../data/results/verification_lexical_reference.json)
accepted 12/12 supported, 9/12 contradicted and 2/12 neutral claims: TP=12,
FP=11, TN=13, FN=0, precision 52.17%, recall 100%, FPR 45.83%.
These are measurements of the lexical fallback only, not BGE or NLI model
quality. Claim cases deliberately include minimal negations, wrong numbers and
plausible unsupported facts. This controlled sample does not measure
end-to-end answer quality or performance on realistic claim distributions.

A subsequent local CPU run on Apple Silicon using PyTorch 2.15.0 and
Transformers 4.57.6 succeeded after constraining PyTorch below 2.16 and
installing SentencePiece. The [neural reference report](../data/results/verification_neural_reference.json)
records BGE support decision accuracy 13/36 (36.11%) and NLI 35/36 (97.22%).
BGE falsely accepted 23/24 unsupported claims; NLI falsely accepted 1/24.
Both accepted all 12 supported claims. NLI corrected 22 decisions without
introducing a new binary support-decision error on this set; three-way NLI
label accuracy was 31/36 (86.11%). These are results on the small curated
claim benchmark, not general verifier accuracy or answer-quality improvement.

## Adapter × RAG factorial ablation

The previous paired pilot compared closed-book and RAG prompts **with the
adapter already loaded**. To separate the effect of the saved QLoRA-trained
adapter from the effect of retrieved evidence, evaluate four conditions:

| Arm | Adapter | Retrieved excerpts |
|---|---|---|
| base_closed | disabled | none |
| adapter_closed | enabled | none |
| base_rag | disabled | fixed |
| adapter_rag | enabled | same fixed excerpts |

The manifest `data/evaluation/qlora_mcq_cases.json` freezes the 58 questions
from the earlier paired pilot (50 random questions and 8 additional scope
questions, 11 in scope overall). It records the source dataset hash, options,
gold answers and reference anchors. The questions follow the training
script's seed-42 holdout convention; this does not independently establish
that the historical model never saw them.

The runner loads the generation model once and uses PEFT's
`disable_adapter()` context manager for the base arms. The tokenizer,
inference precision, prompt template and decoding protocol remain constant
within a run. Retrieval is performed independently of the model
arm, including at most one existing low-relevance broadening retry. Both RAG
arms receive exactly the same query-aware excerpts (up to four, 500
characters each). It records the context hash, source IDs and reference
anchor visibility. Invalid option outputs count as incorrect. Warmup
generations are excluded from timing, and the four arm execution orders
rotate across questions.

Run a two-question smoke test on Apple Silicon (cached generation weights):

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m teleagent_rag.evaluation.adapter_ablation \
  --device mps --variant keyword --limit 2 --answer-mode constrained \
  --out data/results/local/adapter_constrained_smoke.json
```

Prepare the full hybrid evidence without loading the generation model:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m teleagent_rag.evaluation.adapter_ablation \
  --variant hybrid_full --prepare-only \
  --contexts-out data/results/local/adapter_hybrid_contexts.json
```

This requires the embedding and reranker weights, saved router and corpus
indexes. Missing required retrieval components fail rather than silently
falling back. Then reuse the frozen context for the full evaluation:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src python -m teleagent_rag.evaluation.adapter_ablation \
  --device mps --contexts-in data/results/local/adapter_hybrid_contexts.json \
  --answer-mode constrained --out data/results/local/adapter_ablation.json
```

Omit the device override for automatic device selection on other hardware.
Choose new output filenames for repeat runs: existing reports are not
overwritten. The keyword-only smoke run is not a full hybrid comparison.

For each question group, the report includes four accuracies, invalid answers,
generation-only p50/p95 latency, pairwise wins/losses and accuracy changes in
percentage points. Interpret the comparisons as:

- adapter effect without evidence = adapter_closed − base_closed
- adapter effect with evidence = adapter_rag − base_rag
- RAG effect for the base model = base_rag − base_closed
- RAG effect for the adapted model = adapter_rag − adapter_closed
- interaction = adapter effect with evidence − adapter effect without evidence

Retrieval time is reported separately per question. These are MCQ comparisons
of existing weights at the same inference precision, **not** a comparison of
QLoRA versus full fine-tuning or of different quantization methods. They do not
measure claim faithfulness, orchestrator verification/retry, or end-to-end
troubleshooting quality. The small, partially enriched pilot should not be
treated as a representative test set.


### Apple Silicon smoke result

The [two-question smoke report](../data/results/adapter_mps_smoke_reference.json)
was generated locally on MPS FP16 with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`,
using keyword-only retrieval. A previous attempt crashed inside libomp
while loading the first checkpoint shard. The shell-level thread limit
resolved that observed crash; multiple native OpenMP libraries were loaded,
but the exact underlying interaction has not been isolated.

All eight timed generations completed, establishing inference compatibility
for this smoke test. The strict free-generation parser accepted only one of
eight outputs. Seven outputs were invalid, including explanations with
truncated text and answers containing multiple options. These are not
representative accuracy measurements and cannot establish a fine-tuning
or RAG benefit. Preserve the report as a compatibility test, not a full
evaluation.


### Constrained MCQ scoring

The original strict free-output protocol remains available as
`--answer-mode free` (the default, eight generated tokens). For a comparison
of MCQ selection ability rather than answer-format compliance, explicitly
choose `--answer-mode constrained`. All arms receive the same assistant
prefix `Option ` and greedily generate exactly one token restricted to the
valid option digits. The tokenizer must represent each digit as a distinct
single token; otherwise the run fails. No arbitrary default answer is used.

This is forced-choice accuracy, not free-form answer accuracy or evidence
faithfulness. Reports record the selected protocol, generation budget and
thread environment. Do not compare its scores directly with the earlier
free-generation smoke or paired pilot. First run the two-question constrained
smoke test above, then evaluate the complete frozen sample.
