# DualLens AI system design

DualLens compares five technology companies using financial metrics and signals extracted from company AI initiative documents. The notebook prepares qualitative evidence and runs evaluations. The Streamlit app displays rankings, answers document questions, and charts financial data. [Live demo](https://huggingface.co/spaces/shivMi/DualLens-AI) · [Original HLD](HLD.md) · [Low-level design](LLD.md)

This walkthrough follows [Hello Interview’s Agentic System Design Delivery Framework](https://www.hellointerview.com/learn/agentic-system-design/in-a-hurry/delivery).

## 1. Requirements

### Functional requirements

1. **Compare companies by strategy.** Rank Microsoft, Alphabet, Amazon, NVIDIA, and IBM using the Conservative, Balanced, or Growth weight profile. Show the AI and financial contributions behind each total.
2. **Ask questions about company AI initiatives.** Retrieve relevant passages from the bundled reports and use them as context for a model answer. Surface insufficient evidence through the answer.
3. **Inspect financial inputs.** Show the metrics used in ranking and the available three-year price history.

### Non-functional requirements

| Priority | Requirement | How to assess it |
| --- | --- | --- |
| Reproducible scoring | Produce the same scores and ranking from the same features, financial snapshot, and strategy. | Check totals and ranks for all three strategies against fixed inputs. |
| Grounded answers | Scope retrieval to recognized companies and surface insufficient evidence. | Evaluate answers against retrieved excerpts for single-company, cross-company, and out-of-scope questions. |
| Reliability | Warn when financial data is unavailable and surface provider errors in Q&A. | Simulate provider failures and inspect the messages and their effect on the result. |
| Latency | Reuse cached financial snapshots and the Q&A index to keep repeat interactions responsive. | Measure median and p95 time to refresh a ranking and answer a Q&A request. Compare cold and warm caches. |
| Cost | Calculate live rankings in Python from prepared features. Reuse the Q&A index across requests. | Record embedding and chat usage separately for index creation and for each Q&A request. |

### Proposed p95 latency targets

These are starting targets for one active user on a running server. Measure from the browser action to the visible result, including any model or market-data calls. Report hosting wake-up time separately.

| Workflow | Measurement | Proposed p95 target |
| --- | --- | --- |
| Strategy change with a warm financial snapshot | Select a strategy → display the updated ranking. | **≤ 8 seconds** |
| Financial view | Open the view → display the metric table and three-year price chart, including history fetches. | **≤ 25 seconds** |
| Document Q&A with a warm index | Submit a question → display the answer. | **≤ 15 seconds** |
| First document Q&A with a cold index | Submit a question on a running server → display the answer, including PDF indexing and embeddings. | **≤ 60 seconds** |

Benchmark each path and report errors and timeouts alongside latency. Use the same runs to establish a cost baseline.

## 2. Core entities

| Entity | Contents and ownership |
| --- | --- |
| Company and financial snapshot | Ticker, market cap, revenue, P/E ratio, beta, and dividend yield. Price history supplies the chart. |
| AI feature record | Eight signal labels (`none`, `partial`, or `full`) per company, with supporting quote, rationale, and confidence when present. The notebook writes the artifact read by the app. |
| Strategy profile and ranking row | Weights for the financial metrics and AI signals, plus the computed contributions, total, and rank for each company. |
| Reference chunk | Text from a bundled PDF with company and source metadata. Chroma stores embeddings for passage retrieval. |
| Q&A request | The current question, recognized company aliases, retrieved passages, and generated answer. |

## 3. System interface

| User action | Request | Result |
| --- | --- | --- |
| Select an investment strategy | Conservative, Balanced, or Growth. | Ranked table with AI and financial score breakdowns. |
| Submit a question in AI Q&A | Question about company AI initiatives. | Answer based on retrieved company excerpts, an insufficient-evidence response, or a provider error. |
| View Financial Data | Open the financial view for the five supported companies. | A metric comparison and available three-year price chart. |

Streamlit hosts the browser interface and runs the Python handlers in the application process. The notebook provides a separate batch path for creating evidence artifacts and running evaluations. [Application source](../app.py) · [Notebook](../notebooks/DualLens_Analytics.ipynb)

## 4. High-level design

```mermaid
---
config:
  flowchart:
    nodeSpacing: 22
    rankSpacing: 40
---
flowchart TB
    Client["Browser client (Streamlit)"]
    subgraph Backend["Application server (one Python process)"]
        Server["Application interface (Streamlit tab handlers)"]
        subgraph Workflow["Workflow boundary"]
            Work["Workflow execution (Python functions for ranking, Q&A, and financial views)"]
        end
        Server <-->|Run the requested workflow| Work
        Work <-->|Features and financial snapshots| Data[("Data and cache (AI features on disk, snapshots in memory)")]
        Work <-->|Ranking and breakdown| Score["Deterministic tools (Python scoring by strategy)"]
        Work <-->|Knowledge Retrieval| Retrieve["RAG (Python)<br/>Chroma vector DB (in memory)<br/>Reference source (company PDFs)"]
    end
    Client <-->|Selections, questions, and results| Server
    Notebook["Offline evidence preparation (Jupyter notebook)"] -->|Export AI feature file| Data
    Data <-->|Company metrics| Market["External data service (Yahoo Finance via yfinance)"]
    Work <-->|Model context and responses| Model["Model API (OpenAI-compatible)"]
    Retrieve <-->|Document and query embeddings| Model

    classDef access fill:#dbeafe,stroke:#2563eb,color:#172554
    classDef orchestration fill:#ede9fe,stroke:#7c3aed,color:#2e1065
    classDef data fill:#fef3c7,stroke:#b45309,color:#78350f
    classDef tools fill:#cffafe,stroke:#0e7490,color:#164e63
    classDef knowledge fill:#dcfce7,stroke:#15803d,color:#14532d
    classDef inference fill:#fce7f3,stroke:#be185d,color:#831843
    classDef external fill:#f1f5f9,stroke:#475569,color:#0f172a
    class Client,Server access
    class Work,Notebook orchestration
    class Data data
    class Score tools
    class Retrieve knowledge
    class Model inference
    class Market external
    style Backend fill:transparent,stroke:#64748b,stroke-width:2px
    style Workflow fill:transparent,stroke:#7c3aed,stroke-width:2px
```

The workflow sits inside the Streamlit server. On Hugging Face, a Docker container starts that Streamlit process. The notebook prepares AI features separately and writes the file used by the ranking tab. [Space Dockerfile](https://huggingface.co/spaces/shivMi/DualLens-AI/blob/f478e7fa131ca7163f01d9834299d1672910469f/Dockerfile)

### Architecture pillars

#### Components

| Where | What runs there | Role |
| --- | --- | --- |
| **Client (browser)** | Streamlit interface | Presents strategy controls, document Q&A, and financial charts. |
| **Application server** | One Python process with Streamlit handlers, scoring functions, and a RAG retriever with a company scope filter | Calculates rankings from prepared signals and financial metrics. Handles live Q&A with document retrieval. |
| **External dependencies** | OpenAI-compatible model API and Yahoo Finance | Provide chat and embeddings for Q&A, plus financial metrics and price history. |
| **Offline notebook** | Jupyter notebook | Uses model calls to prepare AI features and evaluate results. Exports the feature file for live ranking. |

#### Workflow state and model context

| Item | Where it lives or goes | What it holds |
| --- | --- | --- |
| **Bundled inputs** | **Server disk** | Five company PDFs and the notebook-generated `cache/ai_features.json` used in live scoring. |
| **Financial snapshot cache** | **Server memory**, with a one-hour cache period | Yahoo Finance metrics reused across ranking and financial views. |
| **Chroma vector index** | **Server memory** | Embedded company-document passages, indexed on first Q&A use. |
| **RAG model context** | **Server memory → model API** | Current question + retrieved company-document excerpts + instructions to answer from those excerpts. |

Live ranking computes scores in Python. The notebook runs model-based feature extraction and evaluation separately. [Application source](../app.py) · [Notebook](../notebooks/DualLens_Analytics.ipynb)

### Event sequence

Blue marks the request and result, purple marks workflow execution, and green marks retrieval scope checks.

```mermaid
---
config:
  sequence:
    actorMargin: 26
    wrap: true
---
sequenceDiagram
    participant C as Browser client (Streamlit)
    participant S as Application server (Python)
    participant W as Workflow (in-process Python)
    participant M as Model API (remote)

    rect rgba(59, 130, 246, 0.18)
        C->>S: Select strategy, view metrics, or submit a question
        S->>W: Run the selected tab handler
    end

    alt Ranking or financial data
        rect rgba(124, 58, 237, 0.16)
            W->>W: Load financial data and cached AI features as needed
            W->>W: Compute ranking or render the financial view
        end
    else Document Q&A
        rect rgba(124, 58, 237, 0.16)
            opt First Q&A request since startup
                W->>M: Embed company PDF passages
                M-->>W: Return document embeddings
                W->>W: Build the in-memory Chroma index
            end
        end
        rect rgba(22, 163, 74, 0.16)
            W->>W: Company scope filter (Python) matches recognized aliases
        end
        rect rgba(124, 58, 237, 0.16)
            W->>M: Embed the question for similarity search
            M-->>W: Return query embedding
            W->>W: Retrieve relevant passages from Chroma
            W->>M: Generate a RAG answer
            Note over W,M: Current question + retrieved company excerpts + instructions to answer from them
            M-->>W: Return answer or indicate insufficient evidence
        end
    end

    rect rgba(59, 130, 246, 0.18)
        W-->>S: Return result
        S-->>C: Display ranking, financial data, or answer
    end
```

## 5. Deep dives

### CAP theorem and partition behavior

CAP applies to replicated data. During a partition, replicas that keep answering reads can return an older version of the data. [Gilbert and Lynch’s CAP proof](https://www.comp.nus.edu.sg/~gilbert/pubs/BrewersConjecture-SigAct.pdf)

DualLens currently calculates rankings in one server process from a feature file and a financial snapshot. If snapshots become replicated, **favor availability for read-only rankings** within a freshness limit. An isolated instance can serve its last complete snapshot with the data timestamp and feature version visible. When the snapshot is too old, show that refresh is unavailable. Live document Q&A separately depends on access to the model API.

### Ranking and evidence preparation

The notebook combines per-company PDF summaries and structured signal extraction. Its Section 5B scoring path confines model output to qualitative labels and lets Python compute the score. The Streamlit ranking view reads those labels from [`ai_features.json`](../cache/ai_features.json) and applies the strategy weights to the current financial snapshot. Given the same features, financial data, and strategy, the result is reproducible. The snapshot loader retries company fetches and warns on missing responses. Its zero defaults for unavailable metric values can affect ranking, especially on metrics where lower values score higher.

### Live retrieval and generation

The first Q&A request builds the index from bundled company documents. Each later request searches by similarity and applies a company metadata filter when supported aliases match. A single company uses an exact filter, and multiple companies use a membership filter. A question without a recognized alias searches the full five-company corpus. The model prompt confines the answer to retrieved passages and asks it to acknowledge insufficient evidence. This guardrail is prompt-based. The ranking view uses separate data and scoring functions. [Retrieval and scoring implementation](../app.py)

### Keeping model context within budget

Live Q&A sends the current question and up to five excerpts from the selected retrieval scope. The offline notebook uses map-reduce to summarize chunks independently, then combines those summaries per company before extracting AI features. When tuning retrieval, compare answer grounding and input token counts on the same questions. [Live retrieval](../app.py) · [Notebook summarizer](LLD.md#component-3--map-reduce-summariser)

### Cache and deployment boundary

The notebook feature cache is a file artifact. Streamlit separately caches financial snapshots and the Q&A vector index inside its application process. Yahoo Finance and the configured model endpoint are external network dependencies. Cold Q&A requests pay the PDF ingestion and embedding cost. Warm requests reuse the index.

## 6. Evals

The executed notebook records RAG groundedness and relevance on representative questions and evaluates the Section 5B signal evidence and ranking explanation. It also runs a ±20% sensitivity analysis on the strategy weights. These checks run with the notebook workflow. Live Q&A relies on retrieval scope and prompt instructions.

For comparable repeat runs, use fixed financial snapshots and feature files, verify ranking arithmetic for all three strategies, and test single-company, cross-company, and out-of-scope questions. Record missing-data behavior and measure Q&A latency with a cold and warm index. [Executed notebook](../notebooks/DualLens_Analytics_executed.ipynb) · [Evaluation implementation notes](LLD.md#component-7--evaluation-layer)

## 7. Future improvements

### Prebuild the Q&A index

In the three-user benchmark, requests that shared one cold index build had an observed p95 of 9.32 seconds. The same three questions had a warm p95 of 2.68 seconds. Prebuild and persist the Chroma index with the deployed embedding model so the server can load it before serving questions. Rebuild the index when the document corpus or embedding model changes.

### Check comparison evidence for each company

All three Microsoft–Google comparison requests returned insufficient evidence. Evaluate the retrieved passages for each company and check whether the available evidence supports the comparison. Include questions with incomplete evidence and verify that the app reports the gap.

### Measure cache state and provider latency

Record cache state, provider timing, and errors for each request. Repeat controlled cold and warm tests on an isolated replica with the same three-user workload. Report the sample size, p95, and error and timeout counts for each cache condition against the corresponding Q&A target.
