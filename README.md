# Development and Chunking Optimization of a RAG-Based Chatbot for JRU Student Policy Information

## Try the deployed chatbot

**The JRU Student Handbook Assistant is live:** [Open the chatbot](https://undev-jru-rag-chatbot.streamlit.app/)

Use the deployed app to ask questions about JRU student handbooks and school guides. It retrieves relevant passages from its indexed documents and uses Groq (`openai/gpt-oss-20b`) to draft answers. The app may take a little time to wake up on its free hosting plan. Please avoid entering personal or sensitive information.

This public demo is the runnable chatbot system. The notebook and paper below document the related academic activity on retrieval and chunking optimization; the notebook's reported benchmark results were produced with the earlier Llama 3.1 8B experiment, not the deployed app's GPT-OSS 20B model.

> **Academic learning activity — not a full research study.** The professor provided the test-question workbook and starter notebook for this assignment. The goal was to learn retrieval-augmented generation (RAG), document chunking, retrieval, and GPU benchmarking by following the supplied workflow. The supplied code is not presented as independently authored.

## Project snapshot

| | |
|---|---|
| **Task** | Build and benchmark a multi-document JRU student-policy RAG chatbot; compare chunk size, overlap, and retrieval depth. |
| **Algorithm(s)** | Recursive character splitting, dense semantic retrieval with cosine similarity, and top-*k* retrieval. |
| **Data** | Four JRU policy documents (ESD, JHS, SHS, and COL); 158 nonempty extracted page objects; 19 evaluation questions, including 3 out-of-scope questions. The question workbook is professor-provided. |
| **Target** | No supervised prediction target. The system generates answers grounded in retrieved policy passages. |
| **Workflow** | Extract PDFs, split text into chunks, embed with `all-MiniLM-L6-v2`, index in Chroma, retrieve top-*k* passages, and generate answers through Groq. The project originally used Llama 3.1 8B; because self-hosting its large model required compute resources beyond the project budget, inference was changed to Groq-hosted `openai/gpt-oss-20b`. |
| **Reported results** | Configuration B (800-character chunks, 100-character target overlap, *k*=3) recorded a quality–latency balance score of 0.980, indexed 536 chunks in 2.082 s, and averaged 10.973 s per response. These are reported experimental results, not independently validated accuracy. |
| **Tools** | Python, Jupyter/Google Colab, LangChain, Sentence Transformers, Chroma, Hugging Face Transformers, PyTorch, and an NVIDIA Tesla T4 GPU. |
| **Scope** | Course activity focused on RAG, chunking, retrieval depth, evaluation proxies, and GPU inference timing. |

**View the activity paper:** [Open the PDF](UnDev_Final_IEEE_Report.pdf)

## Model choice and hosting constraint

The project originally used **Llama 3.1 8B Instruct**. Running an 8-billion-parameter model requires suitable GPU/compute resources, and the project had no budget to host that model for a public demo. To make inference feasible without managing paid model-serving infrastructure, the notebook was changed to call Groq-hosted **`openai/gpt-oss-20b`**. This is a different model, not a smaller or identical version of Llama 3.1 8B. The paper’s recorded benchmark results remain tied to the original Llama 3.1 8B experiment; they should not be attributed to GPT-OSS 20B.

## Abstract

This activity examined a retrieval-augmented generation chatbot for answering questions from Jose Rizal University (JRU) school policy documents. The workflow used four school-level documents, 19 test questions, recursive character splitting, `all-MiniLM-L6-v2` embeddings, and Chroma vector storage. The original experiment used locally run, quantized Llama 3.1 8B. Because the project had no budget to host the compute required for a public demo, the notebook was changed to use Groq-hosted `openai/gpt-oss-20b`. This is a different model and did not produce the paper’s benchmark results. Seven chunk-size, overlap, and retrieval-depth configurations were compared. The report identifies 800-character chunks, 100-character target overlap, and top-*k*=3 as the leading quality–latency balance under its chosen heuristic. The professor provided the starter notebook and test-question workbook. Reported measurements are instructional outcomes from one experimental session; incomplete evidence mappings in the scoring workflow mean they should not be interpreted as validated accuracy or perfect retrieval.

## 1. Introduction

JRU student information is distributed across school-level documents, so a chatbot must retrieve relevant passages and distinguish documented policy from unsupported assumptions. This activity explores a RAG workflow, where retrieved text is supplied to a language model as evidence, and studies how chunk size, overlap, and the number of retrieved passages affect index size, response time, and automatic evaluation proxies. The learning objective was to follow the provided experiment and interpret its engineering trade-offs.

## Materials and attribution

The **professor provided the evaluation-question workbook and starter notebook**. The supplied code is not claimed as independently authored. The learning objective was to follow the provided workflow, understand the concepts, and interpret the analysis.

The notebook expects these files in `/content/knowledge_base/`:

- `ESD-GI-2026-2027.pdf`
- `JHS-GI-2026-2027_1.pdf`
- `SHS-GI-2026-2027.pdf`
- `2024-2025-COL-Student-Handbook.pdf`

It also expects `TestQuestions.xlsx` at `/content/TestQuestions.xlsx`. The workbook in this repository is named `UNDEV_RAG_TestQuestions.xlsx`; copy or rename it to `TestQuestions.xlsx`, or update `TEST_QUESTIONS_FILE` in the notebook. The four source PDFs are included in the repository under their filenames listed below.

## 2. Methods

### Data and features

| Data role | Fields / details |
|---|---|
| **Inputs** | Text and page metadata extracted from ESD, JHS, SHS, and COL policy PDFs. |
| **Evaluation questions** | 19 questions with reference answers and difficulty labels; 3 are out of scope. The report says the question records also contain evidence identifiers. |
| **Target (`y`)** | None; this is a generative question-answering system rather than a supervised prediction task. |
| **Source** | Professor-provided `UNDEV_RAG_TestQuestions.xlsx`; four JRU policy PDFs listed above. |

The notebook extracts PDF text page by page, filters empty extracted pages, and preserves source metadata. The report describes 158 nonempty page objects: 24 ESD, 35 JHS, 58 SHS, and 41 COL. These counts refer to loaded nonempty pages and may differ from physical PDF page counts.

### Preparation and modeling workflow

1. Load the four source PDFs and test-question workbook.
2. Extract text from the PDFs and split each page using `RecursiveCharacterTextSplitter`.
3. Embed chunks with normalized `all-MiniLM-L6-v2` vectors and store them in Chroma using cosine distance.
4. Rebuild the index for each of seven configurations; retrieve the top 3 or 5 passages and provide their source metadata to the generator.
5. The original reported experiment generated answers using Llama 3.1 8B Instruct with four-bit NF4 quantization on a GPU. For the current notebook, generation requests go to Groq-hosted `openai/gpt-oss-20b` because the project had no budget to host the original model. This replacement model is not the source of the reported results.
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

Open [`UNDEV_JRU_RAG_Optimization.ipynb`](UNDEV_JRU_RAG_Optimization.ipynb) in Jupyter Notebook or Google Colab. Place the four policy PDFs in `/content/knowledge_base/`, and place the professor-provided workbook at `/content/TestQuestions.xlsx` (or change `TEST_QUESTIONS_FILE` in the notebook). The source PDFs are included in this repository. Copy them into `/content/knowledge_base/` before running the notebook.

The notebook installs its main dependencies in its first setup cell. Groq serves GPT-OSS 20B remotely, so the generator is not downloaded to or hosted by the notebook runtime. This avoids the project having to pay for its own model-hosting compute, subject to Groq account availability and rate limits. The equivalent package list is:

```bash
pip install sentence-transformers langchain-community langchain-text-splitters langchain-huggingface langchain-chroma chromadb pypdf docx2txt openpyxl pandas groq
```

Run the cells in order. Add a `GROQ_API_KEY` secret in Google Colab (or set it as an environment variable) before running the model setup cell; do not place the key in the notebook or commit it to GitHub. Groq API access is subject to current model availability and account rate limits. The paper's recorded benchmark results were generated with the earlier local Llama 3.1 8B setup; changing to `openai/gpt-oss-20b` does not reproduce those model timings or outputs. The notebook's repeated seven-configuration experiment can consume API quota, so for a public demo, run only selected questions/configurations.

## Repository files

| File | Purpose / availability |
|---|---|
| [`UNDEV_JRU_RAG_Optimization.ipynb`](UNDEV_JRU_RAG_Optimization.ipynb) | Professor-provided starter notebook. |
| [`UNDEV_RAG_TestQuestions.xlsx`](UNDEV_RAG_TestQuestions.xlsx) | Professor-provided evaluation-question workbook. |
| [`UnDev_Final_IEEE_Report.pdf`](UnDev_Final_IEEE_Report.pdf) | Activity paper with methods and reported results. |
| [`ESD-GI-2026-2027.pdf`](ESD-GI-2026-2027.pdf), [`JHS-GI-2026-2027.pdf`](JHS-GI-2026-2027.pdf), [`SHS-GI-2026-2027.pdf`](SHS-GI-2026-2027.pdf), [`2024-2025-COL-Student-Handbook.pdf`](2024-2025-COL-Student-Handbook.pdf) | Source policy PDFs expected by the notebook. |
| `README.md` | Activity overview, attribution, methods, reported results, reproduction notes, and limitations. |

All links above use the exact filenames present in the repository root.

## Citation and academic integrity

Retain the attribution that the professor supplied the starter notebook and evaluation workbook. Do not present professor-provided code or data as independently authored. The student's work described here is the course participation, running or reviewing the supplied workflow, interpreting the reported outcomes, and documenting the activity and its limitations.

## License

No license is specified for this activity or its course materials. The notebook, evaluation workbook, and institutional documents are professor- or institution-provided materials. Obtain permission from the instructor and respect institutional document policies before redistributing or reusing them outside the intended academic context.

