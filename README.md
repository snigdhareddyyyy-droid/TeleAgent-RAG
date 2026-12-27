# TeleAgent-RAG
### Resource-efficient agentic RAG for telecom network intelligence

A retrieval-augmented generation system for 5G Radio Access Network (RAN) question answering, troubleshooting and KPI-driven root cause analysis. It combines hybrid search, neural reranking, LangGraph orchestration and bounded verification. The research prototype uses local inference by default and supports hosted answer generation.

## Problem statement

**RAG-based Future-Ready Telecom RAN Assistant** (Samsung ennovateX AX Hackathon 2026, PS10).

Telecom engineers must interpret lengthy, interconnected 3GPP specifications, diagnose alarms and correlate network performance indicators. General-purpose LLMs can confuse protocol identifiers, invent parameter values or lack traceable evidence. The objective is a local assistant that retrieves relevant standards, answers technical questions with sources, and proposes diagnostic steps. The default configuration runs the full workflow locally.

The implementation supports technical knowledge lookup, configuration guidance, troubleshooting and anomaly analysis.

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

The local generation model uses 4-bit NF4 on CUDA or FP16 on Apple MPS and loads a roughly 9M-trainable-parameter LoRA adapter trained on closed-book TeleQnA MCQs. An earlier RAG-aware fine-tuning experiment reportedly degraded closed-book ability, so the closed-book adapter was restored. The runtime supplies retrieved passages in the prompt; it does not update model weights.

### Models and datasets

| Resource | Role |
|---|---|
| [Tele-Llama 3B](https://huggingface.co/AliMaatouk/Llama-3.2-3B-Tele-it) | Telecom-specialized generator |
| [BGE-Large-en-v1.5](https://huggingface.co/BAAI/bge-large-en-v1.5) | Dense embeddings |
| [BGE-Reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) | Cross-encoder reranking |
| [TeleQnA](https://github.com/netop-team/TeleQnA) | MCQs for model adaptation and evaluation |
| [3GPP / ETSI](https://www.etsi.org/standards) | Release 17 knowledge base |
| [SpotLight](https://github.com/netsys-edinburgh/SpotLight) | O-RAN KPI samples |
| [LoRA adapter](https://huggingface.co/fried333/teleagent-rag-lora-adapter), [router](https://huggingface.co/fried333/teleagent-rag-nn-router), [alarm KB](https://huggingface.co/datasets/fried333/teleagent-rag-alarm-kb) | Original project artifacts |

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

### Archived upstream reference runs

The upstream results provide historical context. The synthetic retrieval test reported 85% Hit@5 and 0.771 MRR on 60 questions, a separate cohort from the seven-variant study. The upstream free-output 58-MCQ comparison scored 39/58 with RAG and 40/58 closed-book. Its short-answer pilot scored 12/25 correct and 1/25 correct with citation support. Short-answer latency was 27.63 s p50 and 43.19 s p95 on the reported RTX 4050 laptop. [Synthetic retrieval](teleagent-rag-main/data/results/retrieval_benchmark.json) · [MCQ pilot](teleagent-rag-main/data/results/pilot/paired.json) · [Short-answer pilot](teleagent-rag-main/data/results/pilot/short_answers.json)

## Getting started

The application is in `teleagent-rag-main/`. Original setup recommends Python 3.10+, 16 GB RAM, an NVIDIA CUDA GPU with at least 6 GB VRAM and approximately 15 GB disk space for models and index. Initial model downloads require internet access.

```bash
git clone https://github.com/snigdhareddyyyy-droid/TeleAgent-RAG.git
cd TeleAgent-RAG/teleagent-rag-main
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
python -m src.teleagent_rag.model_loader
python -m src.teleagent_rag.cli --query "What is RRC Reconfiguration?"
```

On Windows, use the appropriate virtual environment activation script.

```bash
# Alarm diagnosis
python -m src.teleagent_rag.cli --anomaly "Handover failure rate exceeds 5%, T304 timer expiring"

# KPI analysis
python -m src.teleagent_rag.cli --kpi data/oran_alarms/spotlight_sample/radio.csv

# Gradio interface (localhost:7860)
python -m src.teleagent_rag.cli --ui

# Reproduce evaluation
python -m src.teleagent_rag.evaluation.paired both
python -m src.teleagent_rag.evaluation.retrieval_benchmark --n 60

# Docker alternative (NVIDIA Container Toolkit required)
docker compose up
```

Start with the [default local configuration](teleagent-rag-main/configs/default.yaml). See [Apple Silicon setup](teleagent-rag-main/README.md#local-inference-on-apple-silicon) or [hosted generation and benchmark commands](teleagent-rag-main/README.md#hosted-answer-generation).

## Repository structure

| Module | Responsibility |
|---|---|
| [orchestrator.py](teleagent-rag-main/src/teleagent_rag/orchestrator.py) | LangGraph state, transitions and retries |
| [agents/](teleagent-rag-main/src/teleagent_rag/agents/) | Query processing, retrieval, generation, verification and diagnostics |
| [ingestion/](teleagent-rag-main/src/teleagent_rag/ingestion/) | PDF parsing, chunking, indexing and KPI preprocessing |
| [router/](teleagent-rag-main/src/teleagent_rag/router/) | Neural category routing |
| [training/](teleagent-rag-main/training/) | LoRA and RAG-aware fine-tuning experiments |
| [evaluation/](teleagent-rag-main/src/teleagent_rag/evaluation/) | Retrieval, paired MCQ and short-answer benchmarks |
| [Original project README](teleagent-rag-main/README.md) | Detailed setup, submission details, artifacts and references |

## Acknowledgements and license
Code license: [Apache 2.0](teleagent-rag-main/LICENSE). External models, specifications and datasets retain their respective terms.
