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
data/datasets/AnsweredQuestions/
data/datasets/UnansweredQuestions/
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
    data/datasets/AnsweredQuestions/dataset_docs_public.json \
    --k=5 \
    --save_directory=outputs/docs
```

The search results are saved as:

```text
outputs/docs/student_search_results.json
```

### Generating answers from saved search results

```bash
uv run python -m src answer_dataset \
    outputs/docs/student_search_results.json \
    --save_directory=outputs/docs
```

This reuses the previously retrieved sources rather than performing the entire search again.

### Evaluating retrieval

A local evaluator is included to make development and regression testing easier.

```bash
uv run python -m src evaluate \
    outputs/docs/student_search_results.json \
    data/datasets/AnsweredQuestions/dataset_docs_public.json
```

The local evaluator is a development tool and does not replace the official Moulinette used during evaluation.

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
Stored chunks
    |
    v
BM25 index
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

During optimisation, section headings were also added as chunk metadata. This allows the retrieval system to understand which section a paragraph belongs to, even when the heading itself is not part of the chunk's text.

The original source text and character indexes remain unchanged.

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

- The filename without its extension.
- The associated section heading, where available.
- The original chunk text.

Adding this information gives the retrieval system additional context without modifying the original source or its character indexes.

This proved particularly useful when questions referred to a specific file, class or documentation section.

### Ranking and reranking

Implemented in `src/retrieval/retriever.py`.

BM25 provides an initial relevance score for every chunk.

The strongest candidates are selected for a second ranking stage. The candidate pool contains at least 30 chunks, or more when the requested value of `k` exceeds 30.

During reranking, the system measures how much of the query is covered by each candidate. Rather than treating every query word as equally important, coverage is weighted using positive inverse document frequency (IDF) values.

The coverage score is then used to calculate a bonus:

```text
adjusted score = BM25 score + bonus

bonus = highest BM25 score * 0.25 * weighted coverage
```

The candidates are sorted again using their adjusted scores, and the requested number of results is returned.

Queries containing no terms present in the index return no results rather than returning an arbitrary selection of unrelated chunks.

## Answer generation

Retrieving relevant information is only the first half of the RAG process.

The retrieved chunks are passed to the context-building stage, which prepares the information for the language model.

The token budget ensures that the context, prompt and generated answer fit within the configured limits.

The prompt combines the question with the retrieved context and instructs the model to base its answer on that information.

The default model is Qwen/Qwen3-0.6B, as required by the subject.

It is a relatively small model, and its ability to interpret complicated technical information is limited. The retrieval system therefore needs to do as much of the groundwork as possible.

A perfectly worded answer is of little value if it is based on the wrong information.

## Performance analysis

The following results were measured locally using the supplied public evaluation datasets and an Apple Silicon MacBook Air.

### Retrieval accuracy

| Dataset | Required Recall@5 | Initial result | Final result |
|---|---:|---:|---:|
| Documentation | 80% | 80.00% | 89.00% |
| Code | 50% | 60.61% | 70.71% |

The final local evaluation covered 100 documentation questions and 99 evaluable code questions.

### System performance

| Measurement | Required limit | Local result |
|---|---:|---:|
| Full corpus indexing | 300 seconds | 18.207 seconds |
| Combined public dataset retrieval | 90 seconds | 26.652 seconds |
| Indexed chunks | — | 42,060 |

The combined retrieval measurement includes two separate CLI invocations and therefore also includes the initialisation overhead of both retrieval pipelines.

These measurements are local development results. They are not measurements from the school's hardware or the private evaluation datasets.

### Optimisation experiments

Getting the initial implementation to work was only part of the project. A significant amount of time was subsequently spent understanding why particular questions failed and whether the retrieval system could be improved without making it unnecessarily complicated.

The experiments were performed incrementally, with benchmarks between changes.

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

One of the more useful lessons from these experiments was that an apparently sensible improvement does not necessarily produce a better result.

Increasing the candidate pool, removing more common words and increasing the reranking bonus all seemed reasonable. The measurements, however, gave us reasons not to retain those changes.

Documentation retrieval was given particular attention because its required threshold is considerably higher than that of code retrieval.

The final implementation was selected based on measured performance rather than the number of optimisation techniques it contained.

## Design decisions and trade-offs

### Lexical retrieval rather than embeddings

BM25 was chosen because it is relatively fast, understandable and particularly useful when searching technical documentation and source code containing specific identifiers.

Its main limitation is that it relies on lexical matching. It cannot inherently understand that two differently worded expressions might have the same meaning.

An embedding-based retrieval system could help address this limitation, but would introduce additional models, dependencies and computational costs.

### Separating source content from searchable metadata

Filenames and section headings are useful for retrieval, but inserting them directly into the original chunk text could interfere with source character indexes.

They are therefore included in the searchable representation while the original source content remains intact.

### Maintaining separate pipelines

Indexing, searching and answering are deliberately separated.

Searching does not require the language model to be loaded. This reduces unnecessary overhead and makes retrieval considerably easier to test independently.

### Error handling

During final evaluation preparation, several issues were discovered where errors were correctly detected internally but were not handled properly at the CLI boundary.

The application was therefore adjusted to handle invalid queries, invalid values of `k`, missing datasets and queries with no matching terms.

The distinction between detecting an error and handling it turned out to be an important lesson in itself.

### What I would improve with more time

There are several areas worth investigating further:

- Preserving parent class and function context when splitting large Python structures.
- Investigating hybrid retrieval combining BM25 with semantic embeddings.
- Improving the balance between exact identifier matches and natural-language queries.
- Exploring more sophisticated reranking techniques.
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

Optimisation proposals were tested against the public datasets, and changes were retained or reverted based on their measured results.

## Final thoughts

The most interesting part of this project was not necessarily getting a language model to answer a question. It was understanding how to provide it with the right information in the first place.

A considerable amount of the work involved testing, questioning assumptions, investigating failures and occasionally undoing something that had seemed like a perfectly good idea.

As it turns out, finding the answer and knowing where to look for it are two very different problems.