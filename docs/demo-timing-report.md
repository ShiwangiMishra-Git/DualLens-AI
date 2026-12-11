# DualLens AI demo timing report

December 11, 2026

At three concurrent sessions, warm Q&A had a 4.52 s empirical p95 over 21 responses. After one restart, the three cold requests finished in 8.60–9.32 s while sharing an index build. [Live DualLens demo](https://huggingface.co/spaces/shivMi/DualLens-AI)

## Measurement method

Three independent browser sessions sent overlapping groups of three requests against revision 6757b3d. This models a small shared demo. Each of seven Q&A prompts ran three times. Q&A was timed from Ask to visible response, excluding page load and restart recovery. [Published application code](https://huggingface.co/spaces/shivMi/DualLens-AI/blob/6757b3d4cb255909a2089720a01c08351a88183d/app.py#L181)

## Latency by workflow

| **Workflow and timing boundary** | **n** | **p95 (s)** | **HLD target (s)** |
| --- | --- | --- | --- |
| Warm Q&A, all responses | 21 | 4.52 | 15 |
| Warm Q&A, substantive answers | 18 | 4.81 | 15 |
| Cold Q&A after one restart | 3 | 9.32 | 60 |
| Warm Q&A, matched follow-up | 3 | 2.68 | 15 |
| Warm strategy change to ranking | 9 | 0.38 | 8 |
| Ready financial tab click to chart | 21 | 0.303 | 25 |
| Tab click after page reload to chart | 3 | 2.06 | 25 |
| Fresh page reload to chart | 3 | 2.50 | — |

## Results and limitations

All 27 Q&A requests returned without provider errors or timeouts. The 21-response warm benchmark had a 3.69 s median. It yielded 18 substantive answers and three Microsoft–Google abstentions. The matched cold and warm waves each answered all three prompts. The cold wave shares one index build. Nearest-rank p95 equals the sample maximum for fewer than 20 observations.

The app builds the chart before tab selection. Three fresh page reloads took 1.97, 2.50, and 2.44 s to chart availability. Tab clicks in those sessions took 1.37, 2.06, and 1.90 s. Every ranking and chart rendered. No Yahoo warnings appeared. Individual ticker coverage was unverified.

## Recommendations

Persist a prebuilt Chroma index using the deployed embedding model. Record cache state, provider timing, and errors per request. Evaluate retrieved evidence for each company on comparison prompts. Repeat controlled cold and concurrent tests on an isolated replica.

## Warm Q&A timings by prompt

| **Prompt** | **1 (s)** | **2 (s)** | **3 (s)** | **Outcome** |
| --- | --- | --- | --- | --- |
| IBM AI initiatives | 4.02 | 3.45 | 3.12 | Answered |
| IBM AI timeline | 4.05 | 3.77 | 2.48 | Answered |
| NVIDIA AI initiatives | 3.04 | 2.05 | 3.15 | Answered |
| Microsoft AI initiatives | 4.81 | 3.83 | 4.52 | Answered |
| Google AI project risks | 3.69 | 4.42 | 3.87 | Answered |
| Amazon AI infrastructure | 4.00 | 3.09 | 3.96 | Answered |
| Microsoft vs. Google enterprise AI | 1.37 | 2.39 | 1.78 | Abstained |

## Matched cold and warm Q&A

| **Prompt** | **Cold (s)** | **Warm (s)** |
| --- | --- | --- |
| IBM AI initiatives | 9.32 | 2.68 |
| Amazon AI infrastructure | 8.60 | 2.41 |
| IBM AI timeline | 9.30 | 2.64 |
| Median | 9.30 | 2.64 |

All three cold requests displayed the indexing indicator after the restart. Three fresh browser sessions repeated the same questions after the shared build and saw no indexing indicator.

## Earlier demo checks

An earlier single-session IBM cold answer took 19.6 s including indexing. Earlier checks recorded a 0.305 s median ranking refresh and 1.11 s median chart appearance from strategy change. After the endpoint update, three warm Q&A answers took 2.5–3.0 s and one comparison reported insufficient evidence. Before the update, Q&A indexing returned HTTP 429 and HTTP 401.
