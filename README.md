# Development and Chunking Optimization of a RAG-Based Chatbot for JRU Student Policy Information

> **Academic learning activity — not a full research study.** The professor provided the test-question workbook and starter notebook for this assignment. The goal was to learn retrieval-augmented generation (RAG), document chunking, retrieval, and GPU benchmarking by following the supplied workflow. The supplied code is not presented as independently authored.

## Project snapshot

| | |
|---|---|
| **Task** | Build and benchmark a multi-document JRU student-policy RAG chatbot; compare chunk size, overlap, and retrieval depth. |
| **Algorithm(s)** | Recursive character splitting, dense semantic retrieval with cosine similarity, and top-*k* retrieval. |
| **Data** | Four JRU policy documents (ESD, JHS, SHS, and COL); 158 nonempty extracted page objects; 19 evaluation questions, including 3 out-of-scope questions. The question workbook is professor-provided. |
| **Target** | No supervised prediction target. The system generates answers grounded in retrieved policy passages. |
| **Workflow** | Extract PDFs, split text into chunks, embed with `all-MiniLM-L6-v2`, index in Chroma, retrieve top-*k* passages, generate answers with Llama 3.1 8B, and compare seven configurations. |
| **Reported results** | Configuration B (800-character chunks, 100-character target overlap, *k*=3) recorded a quality–latency balance score of 0.980, indexed 536 chunks in 2.082 s, and averaged 10.973 s per response. These are reported experimental results, not independently validated accuracy. |
| **Tools** | Python, Jupyter/Google Colab, LangChain, Sentence Transformers, Chroma, Hugging Face Transformers, PyTorch, and an NVIDIA Tesla T4 GPU. |
| **Scope** | Course activity focused on RAG, chunking, retrieval depth, evaluation proxies, and GPU inference timing. |

**View the activity paper:** [Open the PDF](UnDev_Final_IEEE_Report%281%29.pdf)

## Abstract

This activity examined a retrieval-augmented generation chatbot for answering questions from Jose Rizal University (JRU) school policy documents. The workflow used four school-level documents, 19 test questions, recursive character splitting, `all-MiniLM-L6-v2` embeddings, Chroma vector storage, and a locally run quantized Llama 3.1 8B model. Seven chunk-size, overlap, and retrieval-depth configurations were compared. The report identifies 800-character chunks, 100-character target overlap, and top-*k*=3 as the leading quality–latency balance under its chosen heuristic. The professor provided the starter notebook and test-question workbook. Reported measurements are instructional outcomes from one experimental session; incomplete evidence mappings in the scoring workflow mean they should not be interpreted as validated accuracy or perfect retrieval.

## 1. Introduction

JRU student information is distributed across school-level documents, so a chatbot must retrieve relevant passages and distinguish documented policy from unsupported assumptions. This activity explores a RAG workflow, where retrieved text is supplied to a language model as evidence, and studies how chunk size, overlap, and the number of retrieved passages affect index size, response time, and automatic evaluation proxies. The learning objective was to follow the provided experiment and interpret its engineering trade-offs.

## Materials and attribution

The **professor provided the evaluation-question workbook and starter notebook**. The supplied code is not claimed as independently authored. The learning objective was to follow the provided workflow, understand the concepts, and interpret the analysis.

The notebook expects these files in `/content/knowledge_base/`:

- `ESD-GI-2026-2027.pdf`
- `JHS-GI-2026-2027_1.pdf`
- `SHS-GI-2026-2027.pdf`
- `2024-2025-COL-Student-Handbook.pdf`

It also expects `TestQuestions.xlsx` at `/content/TestQuestions.xlsx`. The available workbook is named `UNDEV_RAG_TestQuestions(1).xlsx`; rename it to `TestQuestions.xlsx` or update the notebook path. These four source PDFs are available to the student, but **they are not currently included in this repository workspace**. Add them to the repository or provide them at the expected paths before rerunning the notebook. The notebook and paper are also not currently present in the repository workspace; the repository file list below identifies their source filenames and expected relative links. The workbook is available as a file, but its data could not be extracted for inspection here.

## 2. Methods

### Data and features

| Data role | Fields / details |
|---|---|
| **Inputs** | Text and page metadata extracted from ESD, JHS, SHS, and COL policy PDFs. |
| **Evaluation questions** | 19 questions with reference answers and difficulty labels; 3 are out of scope. The report says the question records also contain evidence identifiers. |
| **Target (`y`)** | None; this is a generative question-answering system rather than a supervised prediction task. |
| **Source** | Professor-provided `UNDEV_RAG_TestQuestions(1).xlsx`; four JRU policy PDFs listed above. The source PDFs are not included in this repository workspace. |

The notebook extracts PDF text page by page, filters empty extracted pages, and preserves source metadata. The report describes 158 nonempty page objects: 24 ESD, 35 JHS, 58 SHS, and 41 COL. These counts refer to loaded nonempty pages and may differ from physical PDF page counts.

### Preparation and modeling workflow

1. Load the four source PDFs and test-question workbook.
2. Extract text from the PDFs and split each page using `RecursiveCharacterTextSplitter`.
3. Embed chunks with normalized `all-MiniLM-L6-v2` vectors and store them in Chroma using cosine distance.
4. Rebuild the index for each of seven configurations; retrieve the top 3 or 5 passages and provide their source metadata to the generator.
5. Generate answers using Llama 3.1 8B Instruct, with four-bit NF4 quantization in the reported GPU run.
6. Perform one warm-up and three timed repetitions per question and configuration; summarize response timings and the notebook's automatic quality proxies.

The tested matrix included a 1000/200/*k*=3 baseline, a 1000/100/*k*=3 low-overlap run, A (400/50/3), B (800/100/3), C (1200/150/3), D (800/200/3), and E (800/100/5). Chunk sizes and overlaps are character counts; overlap is a target setting.

### Technologies

- **Python** for data preparation, embeddings, retrieval, inference, and scoring.
- **Jupyter Notebook / Google Colab** for the guided workflow and experiment execution.
- **LangChain** and **PyPDF** for PDF loading and recursive text splitting.
- **Sentence Transformers** (`all-MiniLM-L6-v2`) and **Chroma** for embeddings and vector search.
- **Hugging Face Transformers**, **PyTorch**, and **bitsandbytes** for quantized model inference.
- **pandas** and **openpyxl** for workbook handling; notebook visualizations and logs support result inspection.

## 3. Results

The following values are **reported in the paper**. Timing and quality values are from the recorded GPU experiment and notebook scoring workflow.

| Model / run | Configuration (chunk / overlap / *k*) | Chunks | Index time (s) | Mean response (s) | Quality proxy | Balance score |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1000 / 200 / 3 | 461 | 2.516 | 12.888 | 29.0 | 0.942 |
| A | 400 / 50 / 3 | 1001 | 3.285 | 10.610 | 28.3 | 0.978 |
| B (selected provisionally) | 800 / 100 / 3 | 536 | 2.082 | 10.973 | 28.8 | 0.980 |
| E | 800 / 100 / 5 | 536 | 2.096 | 13.559 | 29.2 | 0.935 |

Run B had the highest balance score under the notebook's chosen heuristic and its mean response time was 14.9% below the baseline. Run A was slightly faster, and Run E recorded the highest semantic-similarity and quality-proxy values. The report notes that all 133 question-configuration summaries had empty expected-document, expected-page, evidence-unit, and evidence-coverage fields. As a result, some automatic metrics were compromised; the balance score is a provisional operational comparison, not a measure of validated answer accuracy.

### Reproducibility note

The paper reports 399 measured responses (19 questions × 3 timed repetitions × 7 configurations) from one runtime session on an NVIDIA Tesla T4. It reports Python 3.13.16 and PyTorch 2.14.1+cu130 for that session. The notebook's saved logs and outputs are instructional records; rerunning with different library versions, hardware, model access, or repaired evidence mappings may produce different results. The recommended values are selected by the notebook's heuristic and are not independently validated.

## 4. Discussion and limitations

The activity demonstrates an end-to-end RAG pipeline and shows that chunking and retrieval-depth choices can affect index size and response latency. In the reported run, increasing retrieval depth from three to five increased mean response time, while the 800/100 configuration offered a compact index and a favorable score under the chosen rule.

This is a **course learning activity**, not a fully fledged research study. The professor supplied the test workbook and starter notebook, and the assignment focused on learning the concepts and following the workflow. The evaluation used 19 questions both to compare and select configurations, had no independent held-out set, and came from one GPU session. Empty evidence mappings weakened the automatic evaluation; the answer-refusal heuristic was limited, and qualitative inspection found incomplete answers and an unsupported-capacity assumption. The report therefore presents Run B as a provisional configuration recommendation, not a validated accuracy optimum or deployment-ready result.

## Reproduction

Open [`UNDEV_JRU_RAG_Optimization(1).ipynb`](UNDEV_JRU_RAG_Optimization%281%29.ipynb) in Jupyter Notebook or Google Colab. Place the four policy PDFs in `/content/knowledge_base/`, and place the professor-provided workbook at `/content/TestQuestions.xlsx` (or change `TEST_QUESTIONS_FILE` in the notebook). The source PDFs are not included in this repository workspace, so they must be added before the notebook can run end to end.

The notebook installs its main dependencies in its first setup cell. The equivalent package list is:

```bash
pip install transformers accelerate bitsandbytes sentence-transformers langchain-community langchain-text-splitters langchain-huggingface langchain-chroma chromadb pypdf docx2txt openpyxl pandas groq
```

Run the cells in order. The reported local Hugging Face GPU path requires a compatible GPU runtime and may require a Hugging Face token for model access. A Groq API key is required only if using the notebook's Groq backend. To reproduce the paper's GPU experiment, use a GPU runtime and the notebook's recorded experiment matrix. Exact results are not guaranteed across runtime environments.

## Repository files

| File | Purpose / availability |
|---|---|
| [`UNDEV_JRU_RAG_Optimization(1).ipynb`](UNDEV_JRU_RAG_Optimization%281%29.ipynb) | Professor-provided starter notebook; **not currently present in this repository workspace**. |
| [`UNDEV_RAG_TestQuestions(1).xlsx`](UNDEV_RAG_TestQuestions%281%29.xlsx) | Professor-provided evaluation-question workbook; available in the supplied materials, but **not currently present in this repository workspace**. |
| [`UnDev_Final_IEEE_Report(1).pdf`](UnDev_Final_IEEE_Report%281%29.pdf) | Activity paper with methods and reported results; **not currently present in this repository workspace**. |
| `ESD-GI-2026-2027.pdf`, `JHS-GI-2026-2027_1.pdf`, `SHS-GI-2026-2027.pdf`, `2024-2025-COL-Student-Handbook.pdf` | Source policy PDFs expected by the notebook; **not currently included in this repository workspace**. |
| `README.md` | Activity overview, attribution, methods, reported results, reproduction notes, and limitations. |

The relative links above are correctly encoded for the listed filenames. They will resolve on GitHub after the corresponding files are added to the repository at its root. Until then, the README marks those files as unavailable here.

## Citation and academic integrity

Retain the attribution that the professor supplied the starter notebook and evaluation workbook. Do not present professor-provided code or data as independently authored. The student's work described here is the course participation, running or reviewing the supplied workflow, interpreting the reported outcomes, and documenting the activity and its limitations.

## License

No license is specified for this activity or its course materials. The notebook, evaluation workbook, and institutional documents are professor- or institution-provided materials. Obtain permission from the instructor and respect institutional document policies before redistributing or reusing them outside the intended academic context.
