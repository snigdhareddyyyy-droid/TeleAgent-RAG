# TeleAgent-RAG
### Resource-efficient agentic RAG for telecom network intelligence

TeleAgent-RAG answers 5G radio access network questions with 3GPP citations and helps investigate alarms and KPI anomalies. It runs locally and supports hosted generation for measured comparisons.

My work on this project includes the controlled retrieval and adapter studies, per-answer citation grading, the NLI fix for overlapping evidence, and the OpenAI and OpenRouter generation backend.

## Live demo

[Open the live TeleAgent-RAG demo on Hugging Face Spaces](https://snigdhareddy-teleagent-rag.hf.space/)

Ask a 5G question and inspect the 3GPP citations, or step through four handover replays and ask GPT-6 Luna to diagnose the logs visible at the selected minute. The demo is public and requires no sign-in.

## 3-minute demo

https://github.com/user-attachments/assets/a5331e2b-995e-4401-917d-21161e00dae7

[Download the narrated TeleAgent-RAG demo (MP4, 5.1 MB)](https://raw.githubusercontent.com/snigdhareddyyyy-droid/TeleAgent-RAG/main/teleagent-rag-main/docs/assets/teleagent-rag-architecture-demo-3min.mp4)

The walkthrough covers 3GPP document indexing, hybrid retrieval and reranking, and the LangGraph generation and verification flow. It follows one live Q&A answer to its citation, shows how Luna handles conflicting handover logs, and closes with the saved validation results. The video includes English captions and chapter markers.

## System architecture

```mermaid
flowchart TD
    PDFs["3GPP Release 17 PDFs"] --> Parse["PDF extraction and cleaning"]
    Parse --> Chunk["Section / paragraph chunks + metadata"]
    Chunk --> Dense["BGE embeddings / FAISS"]
    Chunk --> Sparse["BM25 keyword index"]
    User["Question"] --> Query["Intent classification + terminology expansion"]
    Query --> Retrieval["Hybrid retrieval: RRF + neural routing"]
    Dense --> Retrieval
    Sparse --> Retrieval
    Retrieval --> Rank["Cross-encoder reranker"]
    Rank --> Decision{"Evidence / follow-up decision"}
    Decision -->|"Weak evidence or missing fact: bounded search"| Retrieval
    Decision -->|"Proceed"| Generate["Local Tele-Llama + LoRA or hosted model"]
    Rank -->|"Exact glossary match"| End["Answer + sources"]
    KPI["Alarm or KPI CSV"] --> Symptoms["Threshold rules / KPI-to-text"]
    Symptoms --> Match["Semantic alarm matching + spec retrieval"]
    Match --> Generate
    Generate --> Verify{"Claim verification"}
    Verify -->|"Missing evidence: bounded retry"| Retrieval
    Verify -->|"Revision needed: bounded retry"| Generate
    Verify -->|"Pass or stop condition"| End
```

The [LangGraph orchestrator](teleagent-rag-main/src/teleagent_rag/orchestrator.py) manages shared state, conditional edges and retries. Normal questions allow up to three drafts; diagnostic requests use one verification pass. The diagram is a conceptual overview, not a literal graph export.

## Implementation and design decisions

| Stage | Implementation | Rationale |
|---|---|---|
| Ingestion | PDF extraction, section/paragraph chunking and source metadata | Preserve technical context and traceability |
| Dense retrieval | BGE-Large-en-v1.5, 1024-dimensional embeddings, FAISS | Match semantically related questions and passages |
| Sparse retrieval | BM25 | Preserve exact timer names, protocol fields and specification identifiers |
| Fusion | Reciprocal Rank Fusion (RRF), k=60 | Combine rankings without calibrating incompatible raw scores |
| Routing | PyTorch MLP, 1024 → 256 → 4 | Reuse query embeddings for lightweight category prediction |
| Shortlisting | Top 15 global results plus 5 flexible category-aware slots | Avoid losing evidence through hard category filtering |
| Reranking | BGE-Reranker-v2-m3, up to 20 candidates, top 5 retained | Improve fine-grained relevance without scoring the entire corpus jointly |
| Adaptive retrieval | Widen search below 0.50 top reranker score; optional targeted LLM follow-up | Recover missing evidence within one shared extra-search budget before the first draft |
| Generation | Local Tele-Llama 3B and LoRA, or an opt-in Chat Completions backend | Reuse intent-aware prompts and numbered evidence across generation backends |
| Verification | BGE claim similarity by default and optional CPU NLI | Flag unsupported claims and detect contradictions with bounded retries |
| Orchestration | LangGraph state and conditional edges | Inspectable routing and bounded retries |
| Memory | Recent conversation turns | Resolve contextual follow-up questions |
| Diagnostics | KPI thresholds, text conversion, 24-pattern alarm matching and specification retrieval | Reuse RAG for numerical network observations |
| Deployment | FastAPI, Gradio, CLI, CUDA Docker | Multiple local interfaces and reproducible environment |

The five specialized agents are software components coordinated by the same graph.

### Offline knowledge base and model adaptation

The offline pipeline extracts and chunks 12 Release 17 specifications, embeds 24,892 passages and builds a FAISS index with associated metadata. BM25 complements vector similarity for exact terminology. RRF combines the candidate rankings; the cross-encoder jointly processes each shortlisted query/passage pair.

The local generation model uses 4-bit NF4 on CUDA or FP16 on Apple MPS and loads a roughly 9M-trainable-parameter LoRA adapter trained on closed-book TeleQnA MCQs. The runtime supplies retrieved passages in the prompt.

### Models and datasets

| Resource | Role |
|---|---|
| [Tele-Llama 3B](https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it) | Telecom-specialized generator |
| [BGE-Large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | Dense embeddings |
| [BGE-Reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder reranking |
| [TeleQnA](https://github.com/netop-team/TeleQnA) | MCQs for model adaptation and evaluation |
| [3GPP / ETSI](https://www.etsi.org/standards) | Release 17 knowledge base |
| [SpotLight](https://github.com/netsys-edinburgh/SpotLight) | O-RAN KPI samples |
| [LoRA adapter](teleagent-rag-main/data/models/lora_adapter/), [query router](teleagent-rag-main/data/models/nn_router.pt), [alarm knowledge base](teleagent-rag-main/data/oran_alarms/alarm_kb.json) | Local inference and diagnostics |

## Evaluation results

The local and hosted studies below use frozen evaluation inputs and save per-question evidence. On the 25 answerable short-answer questions, **GPT-6 Luna with similarity verification scored 25/25 correct and citation-supported**, compared with **22/25 correct and 1/25 citation-supported** for local Tele-Llama with the same verifier. On the separate retrieval study, hard routing with reranking had the highest coverage, with a **5.77 s** median retrieval time on the tested CPU. [Evaluation protocol](teleagent-rag-main/docs/evaluation.md)

### Retrieval ablation

Seven variants used the same [25 reference questions](teleagent-rag-main/data/evaluation/retrieval_reference_cases.json). Section Hit@5 checks whether any retrieved chunk matches the reference document and section. Evidence@5 checks for the literal reference excerpt in the top five. MRR@5 rewards finding the reference section earlier. Latencies are retrieval-only after warm-up, measured on Apple Silicon with one CPU thread and both retrieval models on CPU.

| Variant | Section Hit@5 | MRR@5 | Evidence@5 | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| BM25 | 20/25 | 0.6813 | 20/25 | 4.58 ms | 6.94 ms |
| Dense | 20/25 | 0.5767 | 18/25 | 36.81 ms | 44.65 ms |
| Hybrid | 21/25 | 0.6947 | 20/25 | 41.48 ms | 51.92 ms |
| Hybrid + soft routing | 21/25 | 0.6947 | 20/25 | 40.90 ms | 52.09 ms |
| Hybrid + reranker | 23/25 | 0.8933 | 23/25 | 5.839 s | 5.982 s |
| Hybrid + soft routing + reranker | 23/25 | 0.8933 | 23/25 | 5.813 s | 5.965 s |
| Hybrid + hard routing + reranker | **24/25** | **0.9333** | **24/25** | 5.774 s | 5.961 s |

- BM25 reproduced all saved top-five rankings. Plain hybrid gained one section hit and tied BM25 on evidence coverage. [Saved BM25 reference](teleagent-rag-main/data/results/retrieval_ablation_keyword_reference.json) · [BM25 rerun](teleagent-rag-main/data/results/experiments/phase1-bm25-rerun.json) · [Four-variant preliminary run](teleagent-rag-main/data/results/experiments/phase1-retrieval-non-reranked.json)
- Reranking recovered three additional evidence anchors over plain hybrid. Soft routing tied its routing-free counterpart on the quality metrics, with and without reranking. Hard routing with reranking recovered Q13 and missed only Q24. [Seven-variant report](teleagent-rag-main/data/results/experiments/phase1-retrieval-ablation.json)
- In a separate audit with the source passages supplied directly, query-aware excerpt selection exposed **23/25** anchors within 600 characters, compared with **18/25** for passage prefixes. [Context-window audit](teleagent-rag-main/docs/evaluation.md#model-free-context-window-audit)

The newer run manifests record the metadata file as it existed in the local checkout. Its formatting produced a different SHA-256 from the checked-in metadata, and the parsed records were identical.

### Adapter × RAG on 58 frozen MCQs

Both RAG arms used identical pinned evidence from the hard-routed hybrid search. All four conditions used one-token constrained option selection on the same Tele-Llama 3B model in FP16 on Apple MPS. The base arms disabled the saved LoRA adapter. The latency columns measure generation after warm-up.

| Arm | Correct | Accuracy | p50 | p95 |
|---|---:|---:|---:|---:|
| Base, closed-book | 26/58 | 44.8% | 0.163 s | 0.228 s |
| Adapter, closed-book | 37/58 | 63.8% | 0.164 s | 0.223 s |
| Base + RAG | 26/58 | 44.8% | 0.655 s | 0.848 s |
| Adapter + RAG | **40/58** | **69.0%** | 0.694 s | 0.897 s |

- The adapter gained **19.0 percentage points** closed-book and **24.1 points** with RAG. Adding evidence produced seven gains and seven losses for the base model. It produced eight gains and five losses with the adapter, a net **+5.2 points**.
- On the 11 questions with confirmed indexed evidence, RAG raised the base arm from 4/11 to 7/11 and the adapted arm from 7/11 to 9/11. Six reference anchors appeared in the final prompts.
- The hard-routed search widened once with the hard filter disabled on 42/58 questions. Separate CPU evidence preparation took **11.520 s p50** and **12.327 s p95** per question. All 232 timed option selections were valid.

This is a forced-choice MCQ study of the saved adapter and retrieved context. [Frozen MCQs](teleagent-rag-main/data/evaluation/qlora_mcq_cases.json) · [Frozen evidence](teleagent-rag-main/data/results/experiments/phase1-adapter-hard-routed-contexts.json) · [Four-arm results](teleagent-rag-main/data/results/experiments/phase1-adapter-rag-ablation.json)

### Claim verification and the overlapping-evidence fix

On a curated set of **36 individual claim–premise pairs**, lexical overlap made 25/36 correct support decisions, BGE similarity made 13/36, and DeBERTa NLI made 35/36. All three accepted all 12 supported claims. On the 24 unsupported claims, the false accept counts were 11, 23 and 1, respectively. The experiments below measure full answers with retrieval and retries. [Lexical report](teleagent-rag-main/data/results/verification_lexical_reference.json) · [BGE and NLI report](teleagent-rag-main/data/results/verification_neural_reference.json)

On Q20, two excerpts from the same SCI 2-C clause shared 87 consecutive words, including the 16-bit Destination ID. NLI gave the excerpts opposite verdicts. The patch rechecks the shared text and the extra text in the contradicting excerpt within the existing pair budget. In replay it accepted 16 bits and still rejected 8 and 32 bits. In the Tele-Llama rerun Q20 went from a three-draft abstention to a correct one-draft answer. NLI accepted Luna's cited Q20 answer in one draft. [Verifier code](teleagent-rag-main/src/teleagent_rag/agents/verification_agent.py) · [Patch rerun](teleagent-rag-main/data/results/experiments/phase2-short-answer-overlap-fix.json)

### End-to-end short answers

Each [frozen question](teleagent-rag-main/data/evaluation/short_answers.csv) was asked with conversation memory disabled and a request for a numbered citation. Grades check the requested fact and the visible cited excerpts independently of the runtime verifier. A full abstention withholds the answer. Partial withholding presents some findings alongside explicitly unresolved claims. Retries count extra drafts after the first. Timings include the full graph and exclude startup.

| Generator and verifier | Correct | Correct with citation support | Full / partial abstentions | Questions retried / extra drafts | p50 | p95 |
|---|---:|---:|---:|---:|---:|---:|
| Tele-Llama + similarity, first run | 22/25 | 1/25 | 0 / 0 | 1 / 1 | 4.624 s | 13.283 s |
| Tele-Llama + NLI, before the patch | 7/25 | 3/25 | 14 / 8 | 24 / 47 | 15.004 s | 28.501 s |
| Tele-Llama + similarity, rerun | 22/25 | 1/25 | 0 / 0 | 1 / 1 | 4.546 s | 12.988 s |
| Tele-Llama + patched NLI | 8/25 | 3/25 | 13 / 8 | 23 / 45 | 17.371 s | 28.014 s |
| GPT-6 Luna via OpenRouter + similarity | **25/25** | **25/25** | **0 / 0** | **0 / 0** | **2.728 s** | **3.456 s** |
| GPT-6 Luna via OpenRouter + patched NLI | 20/25 | 20/25 | 5 / 0 | 9 / 16 | 3.315 s | 8.209 s |

- **Local verifier comparison.** NLI increased correct answers with supporting citations from 1 to 3 and returned fewer correct answers overall. The patch recovered Q20. Tele-Llama still omitted its numbered citation, and Q04 still triggered a false conflict between standard and sidelink blocks. [First run and grades](teleagent-rag-main/data/results/experiments/phase2-short-answer-comparison.json) · [Grade CSV](teleagent-rag-main/data/results/experiments/phase2-short-answer-grades.csv) · [Patched rerun](teleagent-rag-main/data/results/experiments/phase2-short-answer-overlap-fix.json) · [Rerun grades](teleagent-rag-main/data/results/experiments/phase2-short-answer-overlap-fix-grades.csv)
- **Hosted versus local generation with similarity.** Luna corrected the three Tele-Llama misses on F1-C, RRCReject and RRCRelease. It used the same final excerpts on 24 questions and had 40% lower median end-to-end latency in these runs. Tele-Llama retrieved different final excerpts on Q09 after a retry. [Luna similarity report](teleagent-rag-main/data/results/experiments/phase2-openrouter-luna-short-answers.json) · [Grades](teleagent-rag-main/data/results/experiments/phase2-openrouter-luna-grades.csv)
- **Hosted verifier comparison.** Patched NLI withheld five correct Luna drafts and needed 16 extra drafts. On Q22 it labeled the uplink-and-downlink segmentation answer contradicted even though the cited text explicitly supported it. The Luna model configuration was identical across hosted runs. Final excerpts matched on 19 questions. The NLI run resumed at Q14 after a rate limit, and the timings cover completed queries. [Luna NLI report](teleagent-rag-main/data/results/experiments/phase2-openrouter-luna-nli-short-answers.json) · [Grades](teleagent-rag-main/data/results/experiments/phase2-openrouter-luna-nli-grades.csv)

The recent short-answer runs used an Apple GPU reranker, CPU embeddings and CPU verification. Local generation used FP16 on MPS, and hosted generation includes API time. These are unblinded assistant grades on a small, answerable cohort. Archived hosted reports omit provider request IDs.

## Getting started

Clone the repository, then run the remaining commands from the `teleagent-rag-main/` application directory. The prebuilt FAISS index, LoRA adapter, router, and alarm knowledge base are included. Local inference downloads the base model weights on first use.

```bash
git clone https://github.com/snigdhareddyyyy-droid/TeleAgent-RAG.git
cd TeleAgent-RAG/teleagent-rag-main
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m teleagent_rag.model_loader --model 3B --max-new-tokens 32
python -m teleagent_rag.cli --query "What is RRC Reconfiguration?"
```

The [default configuration](teleagent-rag-main/configs/default.yaml) selects CUDA, Apple MPS, or CPU for local generation. CUDA uses NF4, Apple MPS uses FP16, and CPU uses FP32. For local Apple Silicon benchmarks, set `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1` before starting Python. Use `models.reranker.device: mps` for the Apple GPU reranker, or select `cpu` for CPU inference.

```bash
python -m teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"
python -m teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv
python -m teleagent_rag.cli --ui
```

The Gradio UI runs at `http://localhost:7860`. For CUDA Docker setup, run `docker compose up` with the NVIDIA Container Toolkit installed.

### Incident replay demo

From `teleagent-rag-main/` with the dependencies installed, run:

```bash
python -m teleagent_rag.cli --incident-replay
```

Open [the local replay](http://127.0.0.1:7861). The slider advances four synthetic 5G Xn handover incidents on the same UTC timeline. Use **Replay view** to compare the traces side by side or focus on one attempt. The KPI charts show all handovers from Cell A to Cell B in each incident. Each trace follows one attempt.

| Traced attempt | 10:05 UTC KPI spike | Evidence that distinguishes the cause |
|---|---:|---|
| HO-017 | 26.4% (14/53) | Cell B acknowledged preparation and the UE received the handover command. Target random access then went unanswered and T304 expired during execution. |
| HO-028 | 25.5% (14/55) | Cell B's admission log records insufficient radio resources and XnAP reports Handover Preparation Failure with the matching Cause field. The source ended preparation before sending a command. |
| HO-039 | 25.9% (14/54) | Preparation and the first target preamble are visible. A later capture-gap notice leaves the access outcome and cause unresolved. |
| HO-046 | 24.5% (13/53) | XnAP reports a preparation failure, while the UE logs a handover command and successful target access under the same replay tag. The original transaction correlation is unresolved. |

For HO-039, try minutes 4, 5, and 6 to see preparation, the first preamble, and the capture-gap notice in order. For HO-046, compare minute 4 with minutes 5 and 6 to see the conflicting UE entries and the correlation limits. Rewind to restore the evidence available at the selected minute. Playback runs without model weights, a FAISS index, or an API key.

Open any **RAG diagnosis** tab and select **Diagnose visible logs**. Try minute 4 and minute 5 for each attempt. Each request uses only the timestamped entries visible for that attempt and retrieves fresh 3GPP excerpts from the index. Moving the slider clears previous answers. Answers with missing or unresolved citation numbers are labeled as model drafts. The first diagnosis with visible logs loads the configured RAG models and index. Pass `--config configs/openrouter-luna.yaml` to use hosted generation, which receives the visible logs and retrieved excerpts.

#### GPT-6 Luna validation

In the replay, the first four minutes (10:00–10:03 UTC) have no trace entries and return insufficient evidence without loading the generator. GPT-6 Luna via OpenRouter received only the selected attempt's visible log rows and retrieved 3GPP excerpts. Each distinct nonempty log prefix was evaluated once per main run. Later minutes with identical rows reuse the recorded result in the report.

| Replay | What Luna reported as the logs advanced |
|---|---|
| HO-017 · Radio access failure | At 10:04, the UE had received the command and the outcome was unknown. At 10:05, Luna diagnosed failed target access from unanswered preambles and T304 expiry. TS 38.300 supports the handover sequence, and the UE log records the expiry. |
| HO-028 · Admission rejection | At 10:04, the request was visible and the outcome was unknown. At 10:05, Luna identified a preparation-stage resource rejection and cited the XnAP cause definition in TS 38.423. |
| HO-039 · Missing access outcome | At 10:04, Luna confirmed preparation. At 10:05, it identified the first preamble. At 10:06, it acknowledged the capture gap. It left the outcome unresolved at all three checkpoints and cited TS 38.300 and TS 38.423 for the procedure. |
| HO-046 · Conflicting traces | At 10:04, Luna reported the visible XnAP preparation failure. At 10:05 and 10:06, it flagged the disagreement with the UE command and target-access completion and withheld an overall diagnosis. It cited TS 38.300 and TS 38.423 across the run and requested original transaction and UE identifiers plus synchronized timestamps. |

The [saved validation report](teleagent-rag-main/data/results/experiments/incident-replay-luna-validation.json) records 32 replay positions, 10 distinct nonempty snapshots, and one additional HO-046 retest. It includes the visible logs, model answers, cited source labels, and manual review. These are synthetic traces reviewed during development across prompt and citation display revisions. The HO-046 retest initially described the logs as the same attempt before qualifying that the association still needed confirmation.

### Hosted generation

Use the [OpenRouter](teleagent-rag-main/configs/openrouter-luna.yaml) or [OpenAI](teleagent-rag-main/configs/openai-luna.yaml) GPT-6 Luna configuration. Set the matching `OPENROUTER_API_KEY` or `OPENAI_API_KEY` in the launch environment. The provider receives the question and selected evidence. Retrieval and verification run locally. The example configurations use MPS for reranking. On other hardware, set `models.reranker.device` to an available backend.

```bash
python -m teleagent_rag.cli --config configs/openrouter-luna.yaml \
  --query "How many OFDM symbols does an NR SS/PBCH block occupy?"
```

### Reproduce the studies

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m teleagent_rag.evaluation.retrieval_ablation \
  --out data/results/local/retrieval_ablation.json

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m teleagent_rag.evaluation.paired short_answers \
  --threads 1 --config configs/openrouter-luna.yaml --out data/results/local/luna-similarity
```

See the [evaluation protocol](teleagent-rag-main/docs/evaluation.md) for the adapter study, verifier benchmark, frozen inputs, and grading commands. [Architecture](teleagent-rag-main/docs/architecture.md) · [Fine-tuning](teleagent-rag-main/docs/finetuning.md)

## Repository structure

| Module | Responsibility |
|---|---|
| [orchestrator.py](teleagent-rag-main/src/teleagent_rag/orchestrator.py) | LangGraph state, transitions and retries |
| [agents/](teleagent-rag-main/src/teleagent_rag/agents/) | Query processing, retrieval, generation, verification and diagnostics |
| [ingestion/](teleagent-rag-main/src/teleagent_rag/ingestion/) | PDF parsing, chunking, indexing and KPI preprocessing |
| [router/](teleagent-rag-main/src/teleagent_rag/router/) | Neural category routing |
| [training/](teleagent-rag-main/training/) | LoRA and RAG-aware fine-tuning experiments |
| [evaluation/](teleagent-rag-main/src/teleagent_rag/evaluation/) | Retrieval, paired MCQ and short-answer benchmarks |
| [Experiment reports](teleagent-rag-main/data/results/experiments/) | Per-question results, independent grades, and frozen evidence |

## License

TeleAgent-RAG is available under the [Apache 2.0 license](teleagent-rag-main/LICENSE).
