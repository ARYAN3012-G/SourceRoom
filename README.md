# GenAI Projects

Two generative-AI projects, each in its own folder with its own code, tests and setup instructions.

| Project | What it does | Pattern | Status |
|---|---|---|---|
| [**SourceRoom**](sourceroom/) | Chat with your documents (PDF, Office, web pages) and get answers with page citations; general questions work too. Google sign-in, Postgres storage, admin dashboard, installable phone app. | RAG: retrieval → reranking → grounded answer | Live: https://aryan30122005-sourceroom.hf.space |
| [**TripPilot**](trip-planner/) | AI trip-planning agent: asks follow-up questions, chooses and calls real travel APIs in a loop until the plan fits, plus a fine-tuned small model for tool calling. | Agent: LLM-driven tool calling | Planned |

Each project is self-contained: open its folder and follow its README.
