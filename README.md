# Village — LLM-Based Mentor–Mentee Recommendation System

Village is an experimental recommendation system that uses large language models (LLMs) to connect mentors and mentees within a professional and research community focused on global health.

The project combines synthetic data generation, profile classification and semantic matching based on professional expertise, skills, motivations and mentorship needs. It also generates a short textual explanation for each suggested match.

## 1. Motivation

The idea behind Village is to explore how LLMs can support recommendation systems when the available dataset is small and user profiles contain a mixture of structured information and free text.

I focused on three aspects of the problem:

- Generating diverse professional profiles from a small initial dataset.
- Matching mentors and mentees based on their expertise, interests and professional objectives.
- Transforming LLM responses into structured recommendations that can be used by an application.

The project also considers profiles written in English and French.

## 2. Main features

- Synthetic profile generation using GPT-3.5 Turbo.
- Prompt design for multilingual and domain-specific data generation.
- Validation of generated profiles.
- Rule-based classification of mentors and mentees, including profiles with both roles.
- Bidirectional mentor–mentee recommendation.
- Natural-language explanations for suggested matches.
- Candidate context preparation and token counting with `tiktoken`.
- Normalization of LLM responses and export to JSON.
- Exploratory experiments using Jupyter notebooks.

## 3. Architecture

```mermaid
flowchart TD
    A[Initial profile dataset] --> B[Load and prepare data]
    B --> C[LLM-based synthetic profile generation]
    C --> D[Validate generated batch]
    D -->|Accepted| E[Synthetic profiles CSV]
    D -->|Rejected| C
    E --> F[Role classification]
    F --> G[Offering mentorship CSV]
    F --> H[Seeking mentorship CSV]
    G --> I[Bidirectional LLM recommendation]
    H --> I
    I --> J[Profiles with recommendation records CSV]
    J --> K[Response parsing and normalization]
    K --> L[Profile matching JSON]
```

### 3.1. Initial dataset

The initial dataset, [`village_questions_answers_customs_25.csv`](datas/village_questions_answers_customs_25.csv), contains 25 fictional profiles described by 27 attributes. These include professional background, areas of expertise, research methods, skills, preferred languages, motivations and mentorship activities.

The data-loading module removes the initial identifiers and names before preparing the profile information for synthetic data generation.

### 3.2. Synthetic data generation

The generation module uses the initial dataset as a set of examples for GPT-3.5 Turbo. The prompt specifies the expected data structure, domain-specific categories, consistency rules, English and French profile content, and the handling of missing values.

Generated profiles receive sequential identifiers. Each batch is checked before being added to the synthetic dataset.

| Parameter | Configuration |
| --- | --- |
| Model | `gpt-3.5-turbo-0125` |
| Temperature | `0.8` |
| Requested completions per batch | 128 |
| Target number of accepted batches | 5 |
| Target dataset size | 640 generated profiles |
| Output | `datas/synthetics.csv` |

### 3.3. Data validation and role classification

The validation module checks the expected columns, numeric fields and years of experience. In particular, it checks `id`, `years_current_job` and `number_connections`, and applies a range of 0–75 to `years_current_job`.

The classification module uses predefined motivation categories to identify three types of profiles:

- **Mentors:** individuals offering mentorship, expertise or professional guidance.
- **Mentees:** individuals seeking mentorship, training or support.
- **Dual-role profiles:** individuals interested in both activities.

The script logs role counts and prepares separate CSV files for the recommendation stage.

### 3.4. Recommendation engine

The recommendation module builds a prompt containing a target profile and a group of candidate profiles represented as CSV text. The model is asked to assess compatibility based on professional expertise, skills, personal descriptions, motivations and activities.

Recommendations are generated in both directions: mentors for mentees and mentees for mentors. Each request asks the model to return candidate identifiers together with a short explanation of the suggested match.

| Parameter | Configuration |
| --- | --- |
| Model | `gpt-3.5-turbo-0125` |
| Temperature | `0.6` |
| Candidate window size | 5 |
| Recommendations requested per prompt | 5 |
| Output | `datas/synthesized_with_records.csv` |

The script also counts prompt tokens using `tiktoken`. Candidate selection currently operates on fixed-size windows rather than ranking all eligible profiles together.

### 3.5. Response normalization

LLM responses may contain different combinations of lists, dictionaries and nested structures. The transformation module parses these records and converts them into a common identifier-to-explanation mapping for JSON export.

Example output format:

```json
{
  "101": {
    "205": "Relevant experience in epidemiology.",
    "307": "Compatible research interests and training needs."
  }
}
```

The outer key is the target profile identifier. Each inner key identifies a recommended profile and its associated explanation.

The output file is `datas/matchings_profiles.json`.

## 4. Project structure

```text
village-llm-recommendation/
├── README.md
├── requierements.txt
├── datas/
│   └── village_questions_answers_customs_25.csv
└── src/
    ├── load_initial_data.py
    ├── generate_synthetic_data.py
    ├── validate_data.py
    ├── classify_roles.py
    ├── recommendations.py
    ├── datas_transformer.py
    ├── recommendations_roles.ipynb
    ├── datas_transformer.ipynb
    └── description.docx
```

| File | Description |
| --- | --- |
| [`load_initial_data.py`](src/load_initial_data.py) | Loading and preparation of the initial dataset. |
| [`generate_synthetic_data.py`](src/generate_synthetic_data.py) | Prompt construction, LLM calls and batched profile generation. |
| [`validate_data.py`](src/validate_data.py) | Validation of generated data. |
| [`classify_roles.py`](src/classify_roles.py) | Motivation-based classification and preparation of candidate groups. |
| [`recommendations.py`](src/recommendations.py) | Candidate context construction and bidirectional recommendation. |
| [`datas_transformer.py`](src/datas_transformer.py) | Parsing and normalization of recommendation records. |
| [`recommendations_roles.ipynb`](src/recommendations_roles.ipynb) | Role-classification experiments. |
| [`datas_transformer.ipynb`](src/datas_transformer.ipynb) | Response-normalization experiments and execution logs. |

## 5. Experimental results

The initial experiments focused on profile classification and the processing of recommendation responses. The saved outputs in the two Jupyter notebooks provide the following observations:

| Metric | Value | Source |
| --- | ---: | --- |
| Initial profiles | 25 | Initial dataset |
| Profile attributes | 27 | Initial dataset |
| Profiles processed during the classification experiment | 128 | `recommendations_roles.ipynb` |
| Recommendation records processed | 177 | `datas_transformer.ipynb` |
| Profile identifiers in the resulting dictionary | 119 | `datas_transformer.ipynb` |
| Logged conversion errors | 16 | `datas_transformer.ipynb` |

One of the main challenges observed during the experiments was the variation in the structure of model-generated responses. Some recommendation records could be converted directly, while others required additional parsing or could not be converted. This motivated the work on response normalization.

The results above describe data processing and conversion. Recommendation relevance and ranking quality have not yet been evaluated against annotated matches. The intermediate CSV files and final JSON from these notebook runs are not included in the current archive.

## 6. Installation and usage

### Requirements

- Python 3.10 (original development setup)
- OpenAI Python SDK
- Pandas
- NumPy
- Tiktoken
- Jupyter Notebook
- A valid OpenAI API key for API-backed experiments

### Environment setup

From the project root, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requierements.txt
```

### API configuration

Set `OPENAI_API_KEY` as an environment variable before running the generation or recommendation scripts.

Linux/macOS:

```bash
export OPENAI_API_KEY="your_api_key"
```

Windows PowerShell:

```powershell
$env:OPENAI_API_KEY = "your_api_key"
```

The original experiments use `gpt-3.5-turbo-0125`. Check model availability before starting a new experiment.

### Pipeline execution order

Run the scripts from the project root in the following order:

```bash
python src/generate_synthetic_data.py
python src/classify_roles.py
python src/recommendations.py
python src/datas_transformer.py
```

| Stage | Output files |
| --- | --- |
| Synthetic data generation | `datas/synthetics.csv` |
| Role classification | `datas/classified_synthetics.csv`, `datas/offering_mentorships.csv`, `datas/seeking_mentors.csv` |
| Recommendation | `datas/synthesized_with_records.csv` |
| Normalization | `datas/matchings_profiles.json` |

The notebooks can also be opened in Jupyter to explore the classification and normalization experiments. Their saved outputs can be read without calling the API. Re-running the experiments requires the corresponding intermediate datasets.

## 7. Current limitations and future work

My next steps for this project are to:

- Harmonize the profile schema across the generation, classification and recommendation modules.
- Correct the role-label mapping and associate recommendation records consistently by profile identifier.
- Improve response validation, duplicate handling, self-match exclusion and support for dual-role profiles.
- Add retry limits, pin dependencies and improve automated testing and reproducibility.
- Explore multilingual embeddings to retrieve relevant candidates from the entire dataset before using an LLM to rerank them.
- Compare the LLM-based approach with TF-IDF and embedding-based recommendation methods.
- Evaluate recommendation quality using annotated matches and metrics such as Precision@K, Recall@K, NDCG@K and coverage, alongside runtime and token consumption.

## 8. Research interests

Through this project, I became particularly interested in the intersection of natural language processing and recommender systems, especially in settings where data is limited and profiles are multilingual.

I would like to explore how semantic retrieval and LLM-based reasoning can be combined to improve matching quality and the usefulness of recommendation explanations.
