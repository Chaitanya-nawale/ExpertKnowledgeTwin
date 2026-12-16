# Expert Knowledge Twin (Xpert)

> AI-powered expert twins grounded in the real-world experiences, values, and knowledge of verified domain experts.

---

## Executive Summary

Students and early-career professionals frequently face high-stakes academic and career decisions, yet access to reliable and personalized mentorship remains limited. Traditional one-to-one mentorship is often expensive, time-consuming, and difficult to access, while scalable alternatives such as online forums or generic AI tools fail to deliver advice that is context-aware and grounded in real-world experience. As a result, users rely on sources they do not fully trust when making decisions that can have long-term personal and professional consequences.

This problem is compounded by the fact that many experienced professionals and creators possess valuable domain knowledge but lack efficient ways to share and monetize it at scale without significant ongoing effort. This creates a mismatch between demand for trusted guidance and the availability of accessible expert input.

To address this gap, we built **Xpert**, a fully functional web application that enables users to access AI-powered expert twins trained on the real-world experience of verified experts. The current MVP focuses on the career and education domain and allows users to:

- Browse verified expert profiles and explore their social presence and background
- Interact with an AI twin via grounded, context-aware chat
- Provide ratings and reviews to reinforce quality and trust

### User Research & Validation

The product was shaped and evaluated through multiple rounds of user research:

- **41** survey respondents exploring pain points, value, and willingness to pay
- **4** creator interviews conducted to validate expert-side value
- **9** qualitative interviews conducted regarding problem formation
- **6** users participating in an MVP evaluation while completing predefined tasks using a think-aloud protocol

Research consistently highlighted two key findings: **cost and accessibility** are the primary barriers to traditional mentorship, and **trust** is a non-negotiable requirement for AI-generated advice. Users expressed significantly higher confidence when advice was clearly linked to a real, verified expert and supported by visible human oversight. The research and MVP validation indicate strong user interest in expert-driven, AI-supported guidance when trust conditions are met. The next recommended step is to improve AI response quality and further align each AI twin's outputs with the expert's authentic voice and reasoning—strengthening answer quality and nuance is critical to reinforcing trust and differentiating Xpert from generic AI tools as the platform scales.

---

## Architecture Overview

The backend orchestration and knowledge retrieval pipeline are powered by **n8n** workflows connected to **Supabase** (PostgreSQL + `pgvector` + Storage) and local/OpenAI-compatible LLM & embedding models:

```mermaid
flowchart LR
    A[Expert Content Upload<br/>PDF / Audio / Text] --> B[Supabase Storage<br/>expert-content]
    B --> C[n8n: InsertToVectorStore]
    C --> D[n8n: ExtractText]
    D --> C
    C -->|Linq-Embed-Mistral| E[(Supabase pgvector<br/>documents)]

    U[User Question] --> F[n8n: ChatWithLocalRAG]
    F -->|Retrieve top-K by expert_id| E
    F -->|Session Memory| G[(Postgres<br/>n8n_chat_histories)]
    F -->|Ministral-3-14B-Instruct| H[Structured JSON Response]
```

### Key Components

| Layer | Technology / Model | Purpose |
| --- | --- | --- |
| **Database & Vector Store** | Supabase (PostgreSQL + `pgvector`) | Stores expert profiles, ratings, favorites, chat history, and document embeddings |
| **Workflow Orchestration** | n8n | Handles document ingestion, text extraction, and RAG chat endpoints |
| **Chat LLM** | `Ministral-3-14B-Instruct-2512` | Generates grounded expert responses in strict JSON format |
| **Embeddings** | `Linq-Embed-Mistral` | Embeds document chunks and user queries for vector similarity search |
| **Audio Transcription** | OpenAI Audio Transcribe | Transcribes uploaded `audio/mpeg` expert content into text |

---

## Repository Structure

```text
.
├── README.md
├── n8n_workflows/
│   ├── ChatWithLocalRAG.json      # POST /webhook/call-local-rag — Grounded RAG chat agent
│   ├── ExtractText.json           # Sub-workflow — Extracts text from PDF, MP3, and TXT files
│   └── InsertToVectorStore.json   # POST /webhook/insert-to-vector-store — Chunks & embeds content
└── supabase/
    └── schema.sql                 # Database extensions, tables, RLS policies, triggers & RPCs
```

---

## n8n Workflows

1. **[`ExtractText.json`](n8n_workflows/ExtractText.json)** *(sub-workflow)*
   - Triggered with a `filePath` input, downloads the file from Supabase Storage (`expert-content`), and routes by `content-type`:
     - `application/pdf` → extracts text via n8n's PDF extractor
     - `audio/mpeg` → transcribes audio via OpenAI
     - `text/plain` → reads plain text directly
2. **[`InsertToVectorStore.json`](n8n_workflows/InsertToVectorStore.json)** *(ingestion webhook)*
   - Exposed at `POST /webhook/insert-to-vector-store` (Header Auth).
   - Calls `ExtractText`, splits content with a Recursive Character Text Splitter (`chunkOverlap: 200`), embeds chunks using `Linq-Embed-Mistral`, and inserts them into Supabase `documents` with `expert_id` and `source_id` metadata.
3. **[`ChatWithLocalRAG.json`](n8n_workflows/ChatWithLocalRAG.json)** *(chat webhook)*
   - Exposed at `POST /webhook/call-local-rag` (Header Auth).
   - Uses an AI Agent (`Ministral-3-14B-Instruct-2512`) with:
     - **Postgres Chat Memory** keyed by `session_id` (context window of 20 messages)
     - **Supabase Vector Store** (`retrieve_knowledge` tool, `topK: 10`, filtered by `expert_id`)
     - **Structured Output Parser** enforcing `{"output": [{"text": "..."}]}`
   - Enforces strict context-only guardrails and returns `"Sorry, I don't know."` when the answer is not present in the retrieved chunks.

---

## Database Schema

[`supabase/schema.sql`](supabase/schema.sql) provisions the required extensions (`pgcrypto`, `uuid-ossp`, `vector`), Row Level Security (RLS) policies, and vector search function:

| Object | Type | Description |
| --- | --- | --- |
| `expert_documents` | Table | Tracks uploaded expert files (`storage_path`, `public_url`); RLS restricts access to owning expert |
| `expert_profiles` | Table | Stores `expert_id`, `short_description`, and CV links with an `updated_at` trigger |
| `expert_ratings` | Table | Stores 1–5 ratings, satisfaction flags, reasons, and question counts (public read, user-owned write) |
| `user_favorite_experts` | Table | Tracks each user's favorited experts |
| `chat_messages` | Table | Persists `user` and `assistant` messages per `expert_id` and `user_id` |
| `documents` | Table | Vector store (`content`, `metadata`, `embedding`) restricted to `service_role` |
| `n8n_chat_histories` | Table | Conversational memory table used by n8n's Postgres Chat Memory node |
| `match_documents` | Function | Cosine-similarity (`<=>`) vector search over `documents` with optional JSONB metadata filtering |

---

## Setup Guide

### 1. Supabase
1. Create a new Supabase project.
2. Run [`supabase/schema.sql`](supabase/schema.sql) in the **Supabase SQL Editor** (ensure `set_updated_at()` exists or is created beforehand if not already present).
3. Create a Storage bucket named `expert-content` for expert knowledge files.

### 2. n8n Workflows
1. Import the three workflow JSON files from [`n8n_workflows/`](n8n_workflows/) into your n8n instance.
2. Configure the required n8n credentials:
   - **Supabase API** (`supabaseApi`)
   - **Postgres** (`postgres`) pointing to your Supabase database
   - **Header Auth** (`httpHeaderAuth`) for securing the webhook endpoints
   - **OpenAI API** (`openAiApi`) pointing to your local inference server (for `Ministral-3-14B-Instruct-2512` & `Linq-Embed-Mistral`) and/or OpenAI (for audio transcription)
3. Update the Supabase Storage URL in `ExtractText.json` (`Download File` node) to match your Supabase project URL, and verify the `ExtractText` workflow ID reference inside `InsertToVectorStore.json`.
4. Activate `InsertToVectorStore` and `ChatWithLocalRAG`.
