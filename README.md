*This project has been created as part of the 42 curriculum by rrasmuss.*

# RAG Against the Machine

## Description

The purpose of this project is to build a Retrieval-Augmented Generation (RAG) system capable of answering questions about the vLLM codebase and its documentation.

Rather than expecting a language model to know everything about a particular codebase, the idea is to find the relevant information first and then give that information to the model alongside the question.

In theory, fairly straightforward. In practice, finding the right information among thousands of files turned out to be considerably more interesting than generating the answer itself.

The project is written in Python and uses BM25 for retrieval and Qwen/Qwen3-0.6B for answer generation. It runs locally and is operated through a command-line interface.

## Instructions

### Requirements

- Python 3.12 or newer
- uv
- Make
- The supplied vLLM 0.10.1 corpus
- The supplied public evaluation datasets
- An internet connection for the initial dependency and model downloads

### Installation

From the project root:

```bash
make install
```

Alternatively:

```bash
uv sync
```

The vLLM corpus should be extracted into:

```text
data/raw/vllm-0.10.1/
```

The public datasets should be placed in:

```text
data/datasets/public/AnsweredQuestions/
data/datasets/public/UnansweredQuestions/
```

### Available Makefile commands

| Command | Purpose |
|---|---|
| `make install` | Install project dependencies |
| `make run` | Launch the command-line interface |
| `make debug` | Run the application through the debugger |
| `make clean` | Remove caches and temporary Python files |
| `make lint` | Run flake8 and the required mypy checks |
| `make lint-strict` | Run the stricter mypy checks |

### Indexing

Before searching or answering questions, the corpus needs to be indexed.

```bash
uv run python -m src index --max_chunk_size=2000
```

The resulting chunks are stored in:

```text
data/processed/chunks.json
```

The default maximum chunk size is 2000 characters and can be changed through the command-line argument.

The indexing stage prepares and stores the original source chunks together with their associated metadata. The BM25 index is subsequently constructed from these stored chunks when the retrieval pipeline is initialised.

### Searching

```bash
uv run python -m src search "How to configure OpenAI server?" --k 10
```

This returns ranked source locations, including the file path and the first and last character indexes of each retrieved chunk.

### Generating an answer

```bash
uv run python -m src answer "How to configure OpenAI server?" --k 10
```

The system retrieves relevant chunks, constructs the context and passes it to the language model.

The default model is:

```text
Qwen/Qwen3-0.6B
```

The model weights are downloaded on the first run if they are not already cached.

### Searching an entire dataset

```bash
uv run python -m src search_dataset \
    --dataset_path data/datasets/public/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory outputs/docs
```

The search results are saved as:

```text
outputs/docs/dataset_docs_public.json
```

The output filename is derived from the input dataset filename. This allows different datasets to be processed into the same output directory without overwriting one another.

### Generating answers from saved search results

```bash
uv run python -m src answer_dataset \
    outputs/docs/dataset_docs_public.json \
    --save_directory=outputs/docs
```

This reuses the previously retrieved sources rather than performing the entire search again.

The generated answers and their associated source references are saved in:

```text
outputs/docs/student_search_results_and_answer.json
```

### Evaluating retrieval

A local evaluator is included to make development and regression testing easier.

```bash
uv run python -m src evaluate \
    outputs/docs/dataset_docs_public.json \
    data/datasets/public/AnsweredQuestions/dataset_docs_public.json
```

The local evaluator is a development tool and does not replace the official Moulinette used during evaluation.

Progress bars are provided during corpus indexing, dataset retrieval and dataset answer generation to make longer operations easier to monitor.

## System architecture

One of the main goals when structuring the project was to avoid putting everything into one enormous class that would eventually become impossible to maintain.

The system is divided into smaller components, each with a reasonably clear responsibility.

```text
Raw corpus
    |
    v
Corpus loader
    |
    v
Chunking
    |-- Python chunker
    |-- Text chunker
    |
    v
Stored chunks and metadata
    |
    v
BM25 index construction
    |-- File-path context
    |-- Hierarchical section context
    |-- Original chunk content
    |
    v
User query
    |
    v
Tokenisation
    |
    v
BM25 retrieval
    |
    v
Candidate reranking
    |
    v
Top K results
    |
    v
Context and token budget
    |
    v
Prompt construction
    |
    v
Language model
    |
    v
Generated answer
```

The indexing, retrieval and generation stages are separated so that changes to one part of the system do not necessarily require changes to the others.

The `AppBuilder` is responsible for connecting the components and constructing the pipelines required by the different CLI commands.

Pydantic models are used to define and validate the data passed between components, including queries, chunks, source locations, datasets and evaluation results.

The application also uses custom exceptions to provide meaningful error messages. Application-specific exceptions share a common parent exception and can therefore be handled centrally at the CLI entry point.

## Chunking strategy

Chunking is the process of dividing larger documents into smaller pieces that can be retrieved individually.

An important consideration is that Python source code and Markdown documentation are structured very differently. Treating them in exactly the same way would mean losing useful information about their respective structures.

Two different chunking strategies are therefore implemented.

### Python chunking

Implemented in `src/indexing/python_chunker.py`.

Python files are parsed using Python's Abstract Syntax Tree (AST).

The intention is to preserve meaningful code structures, such as functions, classes and statements, rather than simply cutting the file every 2000 characters.

Where a structure exceeds the maximum chunk size, it is divided into smaller pieces. Line-based and character-based splitting provide fallback mechanisms when necessary.

If a Python file cannot be parsed because of a syntax error, the chunker can fall back to a simpler approach.

The advantage of AST-based chunking is that the retrieved code is more likely to contain a meaningful unit of functionality.

The disadvantage is that larger classes or functions can lose some of their surrounding context when divided into smaller chunks.

### Text and Markdown chunking

Implemented in `src/indexing/text_chunker.py`.

Documentation is divided according to its structure, including headings, paragraphs, lists, blockquotes and fenced code blocks.

Related blocks are grouped together where the maximum chunk size allows it.

A configurable overlap of 150 characters helps preserve some context between neighbouring chunks within the same section.

During optimisation, section headings were added as chunk metadata. This allows the retrieval system to understand which section a paragraph belongs to, even when the heading itself is not part of the chunk's text.

This was subsequently extended to preserve the complete hierarchy of parent headings.

For example, consider the following illustrative Markdown structure:

```markdown
# Quantization

## Supported hardware

### NVIDIA GPUs
```

A chunk belonging to the final subsection receives the following section metadata:

```text
Quantization > Supported hardware > NVIDIA GPUs
```

A stack of headings is maintained while processing the document. When a new heading is encountered, headings at the same or deeper levels are removed before the new heading is added.

Both ATX and Setext Markdown headings are supported.

This prevents unrelated sibling sections from accumulating while preserving the context provided by parent sections.

The advantage is that a chunk can be associated with the wider subject of the document rather than only its immediate subsection.

The original source text, chunk boundaries and character indexes remain unchanged.

### Why chunk size matters

If chunks are too small, important context can be lost. A retrieved function body might be missing its signature, or a paragraph might be missing the heading explaining what it refers to.

If chunks are too large, relevant information can become diluted by unrelated content. Larger chunks also consume more of the language model's available context window.

The aim is therefore to find a reasonable balance between preserving context and retrieving precise information.

## Retrieval method

The retrieval system uses BM25, implemented through the `rank-bm25` library.

BM25 is a lexical retrieval algorithm. It ranks documents based on the terms they share with a query, while taking into account how common those terms are throughout the corpus, how frequently they occur and the length of the document.

Compared with traditional TF-IDF, BM25 introduces term-frequency saturation and explicit document-length normalisation.

In other words, repeating a word many times does not indefinitely increase a chunk's relevance.

### Tokenisation

Implemented in `src/retrieval/retrieval_utils.py`.

A standard natural-language tokenizer is not necessarily sufficient when working with source code.

Identifiers such as:

```text
max_chunk_size
getInputEmbeddings
GPUModelRunner
```

contain useful information that can be lost if they are treated exclusively as single words.

The tokenizer therefore preserves complete identifiers while also extracting their constituent words.

This makes it possible to match both exact programming identifiers and questions written in more natural language.

A small selection of common words is also removed from queries where other meaningful tokens remain.

### Index construction

Implemented in `src/indexing/bm25_builder.py`.

The searchable representation of each chunk includes:

- The components of its file path, without the file extension.
- The associated hierarchical section heading, where available.
- The original chunk text.

Initially, only the filename was used as additional searchable metadata. However, directory names can also provide useful information about the purpose of a file.

For example, a file named `overview.md` provides relatively little information on its own. Its parent directories may indicate whether it concerns quantization, deployment or another area of the codebase.

The complete file path therefore provides additional contextual information that would otherwise be discarded.

Adding file-path and section context gives the retrieval system more information without modifying the original source or its character indexes.

The BM25 index is constructed using the default parameters of `BM25Okapi`.

### Ranking and reranking

Implemented in `src/retrieval/retriever.py`.

BM25 provides an initial relevance score for every chunk.

The strongest candidates are selected for a second ranking stage. The candidate pool contains up to 30 chunks when `k` is smaller than or equal to 30, or more when the requested value of `k` exceeds 30, subject to the number of available chunks.

During reranking, the system measures how much of the query is covered by each candidate. Rather than treating every query word as equally important, coverage is weighted using positive inverse document frequency (IDF) values.

Each distinct query token is counted only once when calculating coverage.

The weighted coverage is calculated by dividing the combined positive IDF weights of matching query terms by the total positive IDF weight of the distinct query terms.

The coverage score is then used to calculate a bonus:

```text
adjusted score = BM25 score + bonus

bonus = highest BM25 score * 0.25 * weighted coverage
```

The reranking stage uses the same enriched searchable representation as the initial BM25 index, including file-path context, hierarchical section context and original chunk content.

The candidates are sorted again using their adjusted scores, and the requested number of results is returned.

Queries containing no terms present in the index return no results rather than returning an arbitrary selection of unrelated chunks.

## Answer generation

Retrieving relevant information is only the first half of the RAG process.

The retrieved chunks are passed to the context-building stage, which prepares the information for the language model.

The token budget ensures that the context, prompt and generated answer fit within the configured limits.

The configured total context window is 32,768 tokens, with 2,048 tokens reserved for answer generation.

If the complete prompt exceeds the available input budget, the lowest-ranked chunks are progressively removed until the prompt fits.

The prompt combines the question with the retrieved context and instructs the model to base its answer on that information.

The default model is Qwen/Qwen3-0.6B, as required by the subject.

It is a relatively small model, and its ability to interpret complicated technical information is limited. The retrieval system therefore needs to do as much of the groundwork as possible.

A perfectly worded answer is of little value if it is based on the wrong information.

## Performance analysis

The system was benchmarked throughout development using the supplied public evaluation datasets.

Initial development and optimisation were performed on an Apple Silicon MacBook Air. Further testing and optimisation were subsequently performed on the school's Linux hardware.

### Retrieval accuracy

| Dataset | Required Recall@5 | Initial result | Final public result |
|---|---:|---:|---:|
| Documentation | 80% | 80.00% | 87.00% |
| Code | 50% | 60.61% | 70.71% |

The final public evaluation covered 100 documentation questions and 99 evaluable code questions.

The following table provides a more detailed breakdown of the final public retrieval results:

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 |
|---|---:|---:|---:|---:|
| Documentation | 67.00% | 85.00% | 87.00% | 90.00% |
| Code | 44.44% | 66.67% | 70.71% | 78.79% |

The final public documentation Recall@5 is slightly lower than the highest result observed during development.

However, the final implementation provides improved contextual enrichment and stronger public documentation Recall@1 and Recall@3 compared with the earlier configuration.

The highest score on an individual development benchmark is not necessarily the best indication of how well a retrieval system generalises.

### System performance

Historical development measurements on the Apple Silicon MacBook Air:

| Measurement | Required limit | Historical result |
|---|---:|---:|
| Full corpus indexing | 300 seconds | 18.207 seconds |
| Combined public dataset retrieval | 90 seconds | 26.652 seconds |
| Indexed chunks | — | 42,060 |

These measurements were taken before the final file-path and hierarchical heading improvements.

Measurements from the final implementation on the school's Linux hardware:

| Measurement | Required limit | Result |
|---|---:|---:|
| Full corpus indexing | 300 seconds | 28 seconds |
| Public documentation retrieval | — | 22.991 seconds |
| Public code retrieval | — | 24.853 seconds |
| Combined public dataset retrieval | 90 seconds | 47.844 seconds |

The combined public retrieval measurement includes two separate CLI invocations and therefore also includes the initialisation overhead of both retrieval pipelines.

The timing results from the two hardware environments should not be treated as a direct performance comparison, as they involve different hardware and different stages of the implementation.

### Optimisation experiments

Getting the initial implementation to work was only part of the project. A significant amount of time was subsequently spent understanding why particular questions failed and whether the retrieval system could be improved without making it unnecessarily complicated.

The experiments were performed incrementally, with benchmarks between changes.

The following results represent measurements using the public evaluation datasets.

| Experiment | Documentation | Code | Decision |
|---|---:|---:|---|
| Initial implementation | 80.00% | 60.61% | Baseline |
| Filename enrichment in BM25 | 83.00% | 70.71% | Retained |
| Increased candidate pool | No improvement | No improvement | Reverted |
| Coverage bonus of 25% | 84.00% | 69.70% | Retained |
| Filename enrichment in reranking | 85.00% | 70.71% | Retained |
| Expanded stop-word list | 84.00% | 70.71% | Reverted |
| Coverage bonus of 50% | 84.00% | 71.72% | Reverted |
| IDF-weighted coverage | 86.00% | 70.71% | Retained |
| Markdown section context | 89.00% | 70.71% | Retained |
| Content-weighted coverage | 89.00% | 69.70% | Reverted |
| Reduced BM25 length normalisation | 85.00% | 73.74% | Reverted |
| Full file-path context | 88.00% | 71.72% | Retained |
| Hierarchical Markdown headings | 87.00% | 70.71% | Retained |

One of the more useful lessons from these experiments was that an apparently sensible improvement does not necessarily produce a better result.

Increasing the candidate pool, removing more common words and increasing the reranking bonus all seemed reasonable. The measurements, however, gave us reasons not to retain those changes.

Further experiments investigated whether content matches should receive a greater weight than metadata matches during reranking.

This added complexity without providing a measurable improvement in public documentation Recall@5 and was therefore reverted.

Reducing the BM25 length normalisation parameter from 0.75 to 0.50 improved public code retrieval but reduced public documentation retrieval. The default configuration was restored.

The final optimisation stage focused on contextual enrichment rather than further changes to scoring coefficients.

Including the complete file path and preserving parent Markdown headings gave the retrieval system access to information that was already present in the corpus but had previously been discarded during processing.

These changes did not require additional dependencies, embedding models or alterations to the original source content.

Documentation retrieval was given particular attention because its required threshold is considerably higher than that of code retrieval.

The final implementation was selected based on measured performance and the ability to preserve useful contextual information, rather than the number of optimisation techniques it contained or the highest score achieved on a single benchmark.

## Design decisions and trade-offs

### Lexical retrieval rather than embeddings

BM25 was chosen because it is relatively fast, understandable and particularly useful when searching technical documentation and source code containing specific identifiers.

Its main limitation is that it relies on lexical matching. It cannot inherently understand that two differently worded expressions might have the same meaning.

An embedding-based retrieval system could help address this limitation, but would introduce additional models, dependencies and computational costs.

### Separating source content from searchable metadata

File paths and section headings are useful for retrieval, but inserting them directly into the original chunk text could interfere with source character indexes.

They are therefore included in the searchable representation while the original source content remains intact.

Hierarchical section metadata also allows a chunk to retain information about its parent sections without having to duplicate large amounts of surrounding source text.

The trade-off is that contextual enrichment introduces additional searchable terms. Some of these terms may be too general to distinguish between individual chunks.

Contextual information therefore needs to be useful without overwhelming the original content.

### Maintaining separate pipelines

Indexing, searching and answering are deliberately separated.

Searching does not require the language model to be loaded. This reduces unnecessary overhead and makes retrieval considerably easier to test independently.

The current implementation stores the processed chunks but reconstructs the BM25 index when a retrieval pipeline is initialised.

This keeps the stored index format simple and makes changes to tokenisation and retrieval metadata easier to test.

However, it also means that some preparation work is performed repeatedly when the application is invoked through separate CLI commands.

### Error handling

During final evaluation preparation, several issues were discovered where errors were correctly detected internally but were not handled properly at the CLI boundary.

The application was therefore adjusted to handle invalid queries, invalid values of `k`, missing datasets and queries with no matching terms.

The distinction between detecting an error and handling it turned out to be an important lesson in itself.

### What I would improve with more time

There are several areas worth investigating further:

- Preserving parent class and function context when splitting large Python structures.
- Investigating hybrid retrieval combining BM25 with semantic embeddings.
- Improving the balance between exact identifier matches and natural-language queries.
- Investigating morphological normalisation to match different grammatical forms of words.
- Exploring more sophisticated reranking techniques and reducing redundant retrieval results.
- Persisting prepared retrieval indexes to reduce repeated initialisation costs.
- Implementing incremental indexing so that unchanged files do not need to be processed again.
- Expanding automated tests for indexing, retrieval and error handling.
- Improving answer generation and context selection.

The current implementation provides a working foundation for these experiments without requiring the entire system to be rewritten.

## Resources

The following resources are relevant to the technologies and concepts used throughout the project:

- [Python documentation](https://docs.python.org/3/)
- [Python AST documentation](https://docs.python.org/3/library/ast.html)
- [Pydantic documentation](https://docs.pydantic.dev/)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [BM25 and the Probabilistic Relevance Framework](https://doi.org/10.1561/1500000019)
- [Retrieval-Augmented Generation research paper](https://arxiv.org/abs/2005.11401)
- [Hugging Face Transformers documentation](https://huggingface.co/docs/transformers/)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [vLLM documentation](https://docs.vllm.ai/)
- [Python Fire](https://github.com/google/python-fire)
- [uv documentation](https://docs.astral.sh/uv/)
- The supplied 42 project subject, datasets and evaluation resources.

### Use of AI

AI was used throughout the development process as a learning and development tool.

This included discussing architectural decisions, understanding unfamiliar Python concepts and libraries, reviewing and implementing parts of the code, investigating errors, proposing retrieval optimisation experiments and assisting with documentation.

Particular emphasis was placed on understanding the individual components and the reasoning behind their implementation rather than simply obtaining a working solution.

Optimisation proposals were benchmarked incrementally, and changes were retained or reverted based on their measured results.

AI was also used during final evaluation preparation to review the system architecture, explain implementation choices, investigate compatibility issues and identify potential improvements to retrieval accuracy and performance.

## Final thoughts

The most interesting part of this project was not necessarily getting a language model to answer a question. It was understanding how to provide it with the right information in the first place.

A considerable amount of the work involved testing, questioning assumptions, investigating failures and occasionally undoing something that had seemed like a perfectly good idea.

One of the most useful discoveries was that improving retrieval does not necessarily require a more complicated algorithm. Sometimes the information needed to improve the result is already available, but has been discarded somewhere along the way.

As it turns out, finding the answer and knowing where to look for it are two very different problems.
git add README.md
git commit -m "Update documentation for final retrieval implementation"
