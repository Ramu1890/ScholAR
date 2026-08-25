OpenResearcher: AI-Assisted Scientific Research Assistant

OpenResearcher is an AI-powered scientific research assistant developed as part of a dissertation project. The implemented system is designed to help users investigate research questions by rewriting questions, decomposing complex questions into smaller sub-queries, retrieving relevant scientific literature, generating intermediate answers, and synthesising the retrieved information into a final research response.

The implementation is based on a Retrieval-Augmented Generation (RAG) workflow and uses scientific literature from the arXiv corpus as its primary research source.

Project note: This repository contains the dissertation implementation and modifications developed from the OpenResearcher research direction. Published OpenResearcher benchmark results are not presented as results of this implementation.

Table of Contents

Overview

Objectives

System Workflow

Key Features

Architecture

Research Question Processing

Retrieval and Evidence Collection

Answer Generation

User Interface

Technology Stack

Project Structure

Installation

Configuration

Running the System

Complete Execution Sequence

Example Workflow

Evaluation

Limitations

Future Improvements

Academic Context

Citation

Security

Overview

Scientific research often requires searching across a large number of papers, identifying relevant evidence, comparing findings, and synthesising information into a coherent answer.

OpenResearcher addresses this problem by combining information retrieval with large language models.

Instead of treating a research question as a single search query, the implemented workflow can:

Receive a research question.

Rewrite the question into a clearer research-oriented formulation.

Decompose the question into multiple sub-queries.

Retrieve relevant scientific information for each sub-query.

Generate intermediate sub-answers.

Combine the retrieved information and intermediate answers.

Produce a final research-oriented response.

The architecture is intended to reduce the limitations of relying on a language model alone and to provide answers grounded in retrieved scientific literature.

Objectives

The main objectives of the implemented system are:

Improve access to scientific literature.

Reduce manual searching required for research questions.

Decompose complex research questions into manageable information needs.

Retrieve relevant scientific literature from the indexed corpus.

Generate responses grounded in retrieved evidence.

Support multi-step scientific question answering.

Provide an interactive interface for researchers and students.

Demonstrate the practical use of Retrieval-Augmented Generation for scientific research.

System Workflow

The overall workflow is:

                 Research Question
                         |
                         v
                Question Rewriting
                         |
                         v
                Sub-Query Generation
                         |
          +--------------+--------------+
          |              |              |
          v              v              v
      Sub-query 1    Sub-query 2    Sub-query N
          |              |              |
          v              v              v
       Retrieval       Retrieval       Retrieval
          |              |              |
          v              v              v
      Sub-answer     Sub-answer     Sub-answer
          |              |              |
          +--------------+--------------+
                         |
                         v
                  Evidence Synthesis
                         |
                         v
                  Final Answer

This workflow allows different aspects of a complex research question to be investigated independently before the final response is generated.

Key Features

1. Research Question Rewriting

The system can transform the user's original question into a clearer research-oriented question before retrieval.

Original Question
        |
        v
Rewritten Research Question

2. Sub-Query Generation

Complex research questions can be decomposed into smaller information requirements.

For example:

1. Retrieve information about the first research aspect.
2. Retrieve information about the second research aspect.
3. Identify similarities.
4. Identify differences.
5. Identify the role of the relevant technology or method.

3. Scientific Literature Retrieval

Generated sub-queries are used to retrieve relevant information from the indexed scientific corpus.

The retrieval process maintains the association between retrieved information and its source paper metadata.

4. Intermediate Sub-Answers

The system can generate intermediate responses for individual sub-queries before producing the final response.

The interface can expose:

Rewritten question

Generated sub-queries

Retrieved information

Intermediate answers

Final answer

5. Evidence-Grounded Answer Generation

Retrieved information is supplied as contextual evidence to the language-model generation stage.

This allows the final answer to be based on retrieved scientific information rather than relying only on pretrained model knowledge.

6. Interactive Web Interface

The application is implemented using Streamlit and provides an interactive research environment for entering questions and inspecting the generated research workflow.

Architecture

The main logical components are:

+-----------------------------+
|        User Interface       |
|          Streamlit          |
+--------------+--------------+
               |
               v
+-----------------------------+
|    Question Processing      |
|  Question Rewriting         |
|  Sub-query Generation       |
+--------------+--------------+
               |
               v
+-----------------------------+
|       Retrieval Layer       |
|     Qdrant / Retrieval      |
|     Elasticsearch / BM25    |
+--------------+--------------+
               |
               v
+-----------------------------+
|     Evidence Processing     |
|   Retrieval + Sub-answers   |
+--------------+--------------+
               |
               v
+-----------------------------+
|       Answer Synthesis      |
|        Language Model       |
+-----------------------------+

The implemented retrieval layer uses Qdrant and Elasticsearch-based retrieval services. The language-model interface uses an OpenAI-compatible API endpoint configured for the selected model service.

Research Question Processing

The system processes a research question through several stages.

Step 1: Original Question

The user submits a research question through the application.

Step 2: Rewritten Question

The question is reformulated to clarify the information requirements.

Step 3: Sub-Queries

The rewritten question is decomposed into smaller research tasks.

Step 4: Retrieval

Each sub-query is used to retrieve relevant scientific information.

Step 5: Sub-Answers

Retrieved information is processed into intermediate responses.

Step 6: Final Synthesis

The intermediate information and retrieved evidence are combined into a final research response.

Retrieval and Evidence Collection

Scientific literature retrieval is a central component of the system.

The implemented retrieval infrastructure includes:

Qdrant for vector retrieval.

Elasticsearch for search-based retrieval.

Indexed scientific paper content and metadata.

Embedding-based similarity retrieval.

Evidence selection before final generation.

The retrieval workflow can be represented as:

Scientific Papers
       |
       v
Document Processing
       |
       v
Chunking / Representation
       |
       v
Indexing
       |
       v
Research Query
       |
       v
Qdrant / Elasticsearch Retrieval
       |
       v
Relevant Research Information
       |
       v
Evidence Selection
       |
       v
Answer Generation

The project includes separate retrieval services so that the main application can communicate with the retrieval infrastructure through local service endpoints.

Answer Generation

The answer-generation stage uses a language model to process the research question together with retrieved information.

The information supplied to the generation stage can include:

Original research question

Rewritten research question

Generated sub-queries

Retrieved scientific information

Intermediate sub-answers

The final response is then generated from this combined research context.

User Interface

The application uses Streamlit as the interactive web interface.

The interface supports the research workflow and can display intermediate processing stages before the final response.

A simplified representation is:

+--------------------------------------------------+
|                  OpenResearcher                  |
+--------------------------------------------------+
| Research Question                                |
+--------------------------------------------------+
| Rewritten Question                               |
+--------------------------------------------------+
| Sub-Queries                                      |
+--------------------------------------------------+
| Retrieved Information                            |
+--------------------------------------------------+
| Sub-Answers                                      |
+--------------------------------------------------+
| Final Research Response                          |
+--------------------------------------------------+

The application should be started using Streamlit rather than executing ui_app.py directly.

Technology Stack

Component

Technology

Programming Language

Python

Web Application

Streamlit

Language Model Interface

OpenAI-compatible API

Model Service

Groq API

Vector Database

Qdrant

Search / Metadata Retrieval

Elasticsearch

Scientific Corpus

arXiv

Embeddings

Embedding-based document representation

Containerisation

Docker

Environment

Python virtual environment

Version Control

Git

Repository Hosting

GitHub

Table 1. Technology stack used in the OpenResearcher implementation.

Project Structure

A simplified project structure is:

OpenResearcher/
│
├── ui_app.py
├── config.py
├── init.py
│
├── service/
│   ├── hybrid_retriever.py
│   ├── qdrant_retriever.py
│   ├── field_selector.py
│   ├── date_selector.py
│   └── ...
│
├── utils/
│   ├── async_qdrant_retriever.py
│   ├── async_elasticsearch_retriever.py
│   └── ...
│
├── connector/
│   └── ...
│
├── llm/
│   └── chat_llm.py
│
├── tool/
│   └── ...
│
├── images/
│   └── ...
│
├── requirements.txt
├── README.md
└── ...

The exact project structure may change as development continues.

Installation

1. Clone the repository

After creating the GitHub repository:

git clone <YOUR_GITHUB_REPOSITORY_URL>
cd OpenResearcher

2. Create the Python virtual environment

Python 3.10 is recommended for compatibility with the project dependencies.

python -m venv venv

Activate it:

venv\Scripts\activate

3. Install dependencies

pip install -r requirements.txt

Docker Setup

The project uses Docker as part of the local retrieval infrastructure.

Make sure Docker Desktop is installed and running before starting the retrieval services.

Check Docker:

docker --version

If the Qdrant container is not already available, start the required Qdrant service according to the project's Docker configuration.

A typical Qdrant container exposes:

6333
6334

The exact Docker configuration should match the configuration used by the local project.

Configuration

The language-model service is accessed through an OpenAI-compatible interface.

The project uses the GROQ_API_KEY environment variable.

PowerShell

Set the key for the current terminal session:

$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"

Do not put the real key into:

README.md

config.py

Python source files

Git commits

GitHub repository files

The model name and API configuration should remain consistent with the project's local llm/chat_llm.py and configuration files.

Running the System

The following execution order is the recommended procedure used for the local application.

Step 1: Start Docker

Start Docker Desktop.

Make sure the required container services are running before starting the Python retrieval services.

Step 2: Activate the virtual environment

From the project root:

venv\Scripts\activate

The terminal should show:

(venv)

Step 3: Start the Elasticsearch retrieval service

Open a new PowerShell terminal in the project directory.

Activate the environment:

venv\Scripts\activate

Start Elasticsearch retrieval:

python -m utils.async_elasticsearch_retriever

Keep this terminal running.

Step 4: Start the Qdrant retrieval service

Open another new PowerShell terminal in the project directory.

Activate the environment:

venv\Scripts\activate

Start the Qdrant retrieval service:

python -m utils.async_qdrant_retriever

Keep this terminal running.

Step 5: Configure the Groq API key

Open another PowerShell terminal.

Activate the environment:

venv\Scripts\activate

Set the API key:

$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"

The key is available only to the current terminal session.

Step 6: Test the Groq pipeline

Before launching the web application, test the language-model pipeline:

python -u .\test_groq_pipeline.py

The test should complete without an API authentication or model-connection error.

Step 7: Start the Streamlit application

Start the application:

streamlit run .\ui_app.py

Streamlit will display a local address, normally:

Local URL: http://localhost:8501

Open the displayed URL in a browser.

Complete Execution Sequence

For a complete local run, use the following order.

Terminal 1: Elasticsearch

venv\Scripts\activate
python -m utils.async_elasticsearch_retriever

Keep this terminal running.

Terminal 2: Qdrant

venv\Scripts\activate
python -m utils.async_qdrant_retriever

Keep this terminal running.

Terminal 3: Application and testing

venv\Scripts\activate

$env:GROQ_API_KEY="YOUR_GROQ_API_KEY"

python -u .\test_groq_pipeline.py

streamlit run .\ui_app.py

Docker Desktop must remain running throughout the application session.

Execution architecture

                    Docker Desktop
                         |
                         v
                Qdrant Infrastructure
                         |
                         v
+------------------------+------------------------+
|                                                 |
v                                                 v
Elasticsearch Service                       Qdrant Service
|                                                 |
+------------------------+------------------------+
                         |
                         v
                  Retrieval Layer
                         |
                         v
                   Groq API
                         |
                         v
                  Streamlit UI
                         |
                         v
                  Research Answer

Example Workflow

A typical research interaction follows this sequence.

User question

Compare the use of machine learning in
metamaterial inverse design and quantitative finance.

Rewritten question

The system reformulates the question into a more explicit research task.

Generated sub-queries

1. Retrieve information about machine learning
   in metamaterial inverse design.

2. Retrieve information about machine learning
   in quantitative finance.

3. Identify similarities between the two applications.

4. Identify differences between the two applications.

5. Identify the specific role of machine learning
   in each field.

Retrieval

Each sub-query is processed through the retrieval layer.

Intermediate answers

The system generates intermediate answers from the retrieved information.

Final response

The retrieved evidence and intermediate information are synthesised into a final research response.

Evaluation

The dissertation evaluation included controlled retrieval tests and an end-to-end system test.

The completed retrieval evaluation recorded:

MRR = 1.0000

Hit@5 = 1.0000

Hit@10 = 1.0000

Precision@5 = 1.0000

Precision@10 = 1.0000

The recorded average retrieval latency was approximately 5361.33 ms for the four-query controlled evaluation.

An additional FAISS validation recorded:

Hit@1 = 1.0000

Hit@3 = 1.0000

MRR = 1.0000

The end-to-end evaluation also demonstrated the integration of vector retrieval, Elasticsearch/BM25 retrieval, evidence selection and language-model generation.

These results are reported in the dissertation documentation and should not be confused with the published OpenResearcher benchmark results.

Limitations

1. Language-model dependency

Generated response quality depends partly on the selected language model and its API service.

2. Retrieval quality

Poor retrieval can result in incomplete or less relevant evidence being supplied to the generation stage.

3. Scientific corpus coverage

The quality and coverage of the indexed research corpus affect the information available to the system.

4. API limitations

External language-model services may impose token, rate, or usage limitations.

5. Hallucination risk

Retrieval does not guarantee that every generated statement is correct. Scientific claims should be checked against the original papers before being used as authoritative academic evidence.

6. Evaluation scale

The completed quantitative retrieval evaluation used a limited number of controlled test queries. The results therefore demonstrate successful operation on the tested cases rather than universal retrieval performance.

Future Improvements

Potential improvements include:

Larger-scale retrieval benchmarking.

More advanced retrieval and ranking methods.

Improved source attribution.

More robust evidence verification.

Improved handling of multi-hop research questions.

Support for additional scientific databases.

More efficient processing of large scientific corpora.

Improved caching and API-rate-limit handling.

Larger-scale evaluation of multi-turn instruction following.

More comprehensive hallucination evaluation using labelled claims.

Academic Context

This implementation was developed as part of a dissertation project investigating the use of artificial intelligence and Retrieval-Augmented Generation for scientific research assistance.

The project builds on established research in:

Large language models

Information retrieval

Retrieval-Augmented Generation

Scientific question answering

Vector-based retrieval

Research automation

The implementation is intended as a research prototype and should be used as an assistance tool rather than as a replacement for expert scientific judgement.

Citation

This project builds on the OpenResearcher research direction:

@inproceedings{zheng2024openresearcher,
  title={OpenResearcher: Unleashing AI for Accelerated Scientific Research},
  author={Zheng, Yuxiang and
          Sun, Shichao and
          Qiu, Lin and
          Ru, Dongyu and
          Cheng, Jiayang and
          Li, Xuefeng and
          Lin, Jifan and
          Wang, Binjie and
          Luo, Yun and
          Pan, Renjie and
          others},
  booktitle={Proceedings of the 2024 Conference on Empirical
             Methods in Natural Language Processing:
             System Demonstrations},
  pages={209--218},
  year={2024}
}

Related research

The dissertation also considers research on Retrieval-Augmented Generation, information retrieval, large language models, and hallucination in generated text.

Security

Never commit credentials to GitHub.

The following files and values must remain private:

.env
*.env
API keys
Access tokens
Passwords
Cloud credentials
Private configuration

A recommended .gitignore includes:

.env
*.env
__pycache__/
*.pyc
venv/
.venv/
qdrant_storage/
*.log

Before pushing the repository, search the project for accidentally embedded credentials.

For PowerShell, review tracked and untracked files with:

git status

Then inspect configuration files before the first commit.

If an API key has already been exposed, revoke it and generate a new key before pushing the repository.

Disclaimer

This repository contains a dissertation implementation of an AI-assisted scientific research system.

Generated answers should be treated as research assistance and should be verified against the underlying scientific literature before being used as authoritative academic evidence.