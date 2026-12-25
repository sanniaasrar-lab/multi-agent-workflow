"""Small built-in knowledge base used by the Researcher agent offline.

Each entry has keywords for matching, short facts, and a source label that
the Writer cites as [n] in the report. In production this step is replaced
by web search / a vector store (RAG) — see README "Future work".
"""

KNOWLEDGE_BASE: list[dict] = [
    {
        "title": "Retrieval-Augmented Generation (RAG)",
        "keywords": ["rag", "retrieval", "augmented", "generation", "vector", "embedding"],
        "source": "Built-in KB: RAG overview",
        "facts": [
            "RAG combines a retriever that finds relevant documents with a language model that generates an answer grounded in those documents.",
            "Documents are split into chunks, converted to embeddings, and stored in a vector index for similarity search.",
            "Hybrid search mixes keyword matching (BM25) with vector similarity to improve recall.",
            "Citations let readers verify each claim against its source chunk, which reduces hallucination risk.",
            "RAG quality is measured with retrieval metrics such as Hit Rate and MRR, plus faithfulness checks on the answer.",
        ],
    },
    {
        "title": "AI Agents and Multi-Agent Systems",
        "keywords": ["agent", "agents", "multi-agent", "langgraph", "workflow", "orchestration"],
        "source": "Built-in KB: AI agents overview",
        "facts": [
            "An AI agent is a system that perceives input, decides on actions, and uses tools to complete a goal.",
            "Multi-agent systems split a task between specialised agents, for example a planner, a researcher, a writer, and a reviewer.",
            "Graph-based orchestration (such as LangGraph) models agents as nodes and transitions as edges over a shared state.",
            "Conditional routing lets a reviewer agent send work back for revision until quality checks pass or a limit is reached.",
            "Shared state and step limits keep multi-agent runs observable and prevent infinite loops.",
        ],
    },
    {
        "title": "Large Language Models (LLMs)",
        "keywords": ["llm", "large language model", "transformer", "gpt", "language model"],
        "source": "Built-in KB: LLM overview",
        "facts": [
            "Large language models are transformer neural networks trained to predict the next token on very large text corpora.",
            "Instruction tuning and RLHF align a base model to follow user instructions and answer helpfully.",
            "Context window size limits how much text a model can consider in one request.",
            "Temperature controls randomness: lower values give more deterministic, focused answers.",
            "LLM outputs should be evaluated for accuracy, faithfulness, and safety before production use.",
        ],
    },
    {
        "title": "Prompt Engineering",
        "keywords": ["prompt", "prompting", "few-shot", "chain-of-thought"],
        "source": "Built-in KB: Prompt engineering overview",
        "facts": [
            "Prompt engineering is the practice of writing instructions that reliably produce the desired model behaviour.",
            "Few-shot prompting includes worked examples in the prompt so the model copies the pattern.",
            "Chain-of-thought prompting asks the model to reason step by step before giving a final answer.",
            "Structured output prompts ask for JSON with a fixed schema so downstream code can parse results safely.",
        ],
    },
    {
        "title": "Fine-Tuning with LoRA",
        "keywords": ["fine-tuning", "finetuning", "lora", "qlora", "training", "adapter"],
        "source": "Built-in KB: Fine-tuning overview",
        "facts": [
            "Fine-tuning adapts a pre-trained model to a specific task or domain using labelled examples.",
            "LoRA freezes the base model and trains small low-rank adapter matrices, cutting memory and compute cost.",
            "QLoRA combines 4-bit quantisation with LoRA so large models can be tuned on a single GPU.",
            "Good fine-tuning needs clean instruction data and a held-out evaluation set to check for overfitting.",
        ],
    },
    {
        "title": "LLM Evaluation",
        "keywords": ["evaluation", "eval", "benchmark", "faithfulness", "ragas", "metrics"],
        "source": "Built-in KB: LLM evaluation overview",
        "facts": [
            "LLM evaluation measures answer quality with labelled test sets instead of eyeballing a few examples.",
            "Retrieval metrics such as Hit Rate@k and MRR show whether the right documents are being found.",
            "Faithfulness checks whether every claim in an answer is supported by the retrieved context.",
            "LLM-as-a-judge uses a strong model to grade outputs against a rubric when human labels are expensive.",
        ],
    },
]


def search_knowledge_base(topic: str, limit: int = 5) -> list[dict]:
    """Return research notes ({fact, source}) whose entry matches the topic."""
    text = topic.lower()
    scored = []
    for entry in KNOWLEDGE_BASE:
        score = sum(1 for kw in entry["keywords"] if kw in text)
        if entry["title"].lower() in text:
            score += 3
        if score:
            scored.append((score, entry))
    scored.sort(key=lambda pair: -pair[0])

    notes: list[dict] = []
    for _, entry in scored:
        for fact in entry["facts"]:
            notes.append({"fact": fact, "source": entry["source"]})
            if len(notes) >= limit:
                return notes
    return notes
