# Chat with my course notes: a RAG assistant, measured

A question-answering assistant over my Operating Systems lecture slides. You ask a question in plain English, and it answers **only from the slides** and cites the file and page it used. If the answer is not in the notes, it says so instead of guessing.

The point of this project is not the chatbot. It is the **measurement**: I built a test set, compared four retrieval setups, and checked the generated answers by hand.

<!-- TODO: add a screenshot or a 60-90 second demo link here -->
**Demo:** _add link or screenshot_

## How it works

![RAG architecture](docs/rag_architecture.png)

| Stage | What I used |
|---|---|
| Load | `pypdf` text extraction, keeping file name and page number for every page |
| Chunk | 200 words per chunk, 40 words of overlap |
| Embed | `sentence-transformers` `all-MiniLM-L6-v2` (384 dimensions, normalised vectors) |
| Store and search | Chroma (in-memory), cosine-equivalent distance |
| Rerank | Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`: retrieve the top 10, keep the best 3 |
| Generate | Gemini model via the Google GenAI SDK, prompted to answer **only** from the retrieved context and cite sources |

**Data:** 4 lecture PDFs (76 pages with extractable text, 77 chunks).

## Results

### Test set

31 questions I wrote by hand, each with the page(s) that contain the answer:
- 15 on the first deck (direct, reworded, list/comparison and multi-page questions)
- 16 on the other three decks (processes and schedulers, CPU scheduling, process synchronisation)

**Metrics:** recall@3 (right page in the top 3), recall@1 (right page ranked first), MRR (average of 1 / rank of the first correct result).

### Four setups compared

| Setup | recall@3 | recall@1 | MRR |
|---|---|---|---|
| Baseline: 1 slide per chunk, embeddings only | 0.90 | 0.58 | 0.72 |
| Merge 3 neighbouring slides per chunk | 0.94 | 0.81 | 0.87 |
| **No merge + reranker (final choice)** | **1.00** | **0.84** | **0.91** |
| Merge 3 + reranker | 0.94 | 0.81 | 0.87 |

### How many slides to merge?

| Slides per chunk (stride) | Chunks | recall@3 | recall@1 | MRR |
|---|---|---|---|---|
| 1 (no merging) | 77 | 0.90 | 0.58 | 0.72 |
| 2 (1) | 79 | 1.00 | 0.71 | 0.83 |
| 3 (2) | 51 | 0.94 | 0.81 | 0.87 |
| 4 (3) | 42 | 0.94 | 0.77 | 0.85 |
| 5 (4) | 36 | 0.97 | 0.81 | 0.88 |

### Answer quality (hand-graded)

10 questions run through the two finalists: 7 answerable from the notes and 3 control questions.

| | Merge 3 | No merge + reranker |
|---|---|---|
| Correct answers (7 answerable questions) | 5 / 7 | 7 / 7 |
| Citations | Page ranges such as "13,14,15" | Exact page |
| Out-of-scope questions refused correctly | 2 / 2 | 2 / 2 |

No made-up answers appeared in the 20 generated answers. The two merged-setup failures were false "I don't know" replies, caused by retrieval not returning the right slide.

## What I found

1. **Slide decks produce tiny chunks.** Many slides hold a title and a few bullets, which is too little text to match a question. Both merging neighbouring slides and adding a reranker fix this (recall@1 from 0.58 to about 0.8), but they **do not stack**: merge + reranker was no better than merge alone.
2. **More documents made retrieval harder.** On my original 15 questions, going from 1 PDF to 4 PDFs kept recall@3 at 1.00 but dropped recall@1 from 0.73 to 0.60 (MRR 0.84 to 0.77), because similar slides from different decks started competing.
3. **Bigger chunks plateau.** Gains levelled off at about 3 slides per chunk. Bigger chunks cost more tokens per answer without a clear benefit.
4. **Merging hurts citations.** A merged chunk spans several pages, so the answer cites "pages 13,14,15". Single-slide chunks plus a reranker cite the exact page. That, plus the answer grading, is why I chose the reranker setup.
5. **A retrieval hit is not an answer.** Some slides are images with only a title as text. Retrieval can "hit" the title, but the model has nothing to answer from. In that case the system correctly says it does not know.

## Limitations (please read)

- **Small, hand-written test set.** 31 questions; one question is worth about 3 percentage points, so differences of one question are noise. I also used the same questions to choose the setup, so the numbers are optimistic. There is no held-out set.
- **Page-level metric.** A merged chunk covers up to 3 pages and counts as a hit if any of them is right, which is more lenient than 1-page chunks.
- **Answer grading is small and manual.** 10 questions, graded by me, with a sample biased toward questions that were hard in retrieval.
- **Image-only slides are invisible.** In one deck, 17 of 24 pages have no text layer (worked examples, Gantt charts, handwritten notes). Text extraction skips them, so questions about them cannot be answered.
- **Not measured:** latency and cost per query, hybrid keyword search (BM25), and LLM-as-judge scoring.
- **Model names change.** The Gemini model name in the notebook worked when I ran it. If you get a 404, pick a current model name from the model list.

## Next steps

- Transcribe image-only slides with OCR or a vision model, then re-run the image-only questions to measure the gain.
- Larger test set with a held-out portion, written by someone other than the person tuning the system.
- Add hybrid (BM25 + embeddings) search and compare.
- Track latency and token cost per setup.

## Run it

1. Open `rag_notes.ipynb` in Google Colab.
2. Get a Gemini API key from Google AI Studio and store it in Colab **Secrets** under the name `GEMINI_API_KEY` (turn on notebook access). Never paste the key into a cell.
3. Create a folder `notes/` and upload your own PDFs. My lecture slides are not included.
4. Set `LLM_MODEL` in the config cell to a model your key can use.
5. **Runtime, then Run all.**

The notebook is organised as: load, chunk, embed and store, evaluate retrieval, generate, experiments, final pipeline.

## Repository layout

```
rag_notes.ipynb          # full pipeline, experiments and final pipeline
docs/rag_architecture.png
notes/                   # put your PDFs here (not included)
README.md
```

## How this was built

I built this in Google Colab over several sessions, with an AI assistant (Claude) helping me design the steps and write and debug code. I ran every step, wrote and checked the test questions against the slides, graded the answers, and can explain each part of the pipeline.

<!-- TODO: add your name, GitHub profile and LinkedIn here -->
