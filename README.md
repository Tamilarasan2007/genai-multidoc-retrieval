## Design and Implementation of a Multidocument Retrieval Agent Using LlamaIndex

### AIM:
To design and implement a multidocument retrieval agent using LlamaIndex to extract and synthesize information from multiple research articles, and to evaluate its performance by testing it with diverse queries, analyzing its ability to deliver concise, relevant, and accurate responses.

### PROBLEM STATEMENT: To develop an intelligent retrieval agent that can read multiple research papers, retrieve relevant information from each document, and generate accurate, concise answers to user queries using LlamaIndex and Groq LLM.

### DESIGN STEPS:

#### STEP 1: Load the three research PDF documents using SimpleDirectoryReader and create vector indexes using VectorStoreIndex.

#### STEP 2: Create vector search and summary query tools for each document and connect them with the Groq LLM.

#### STEP 3: Create a FunctionAgent to retrieve and combine relevant information from multiple research papers and generate accurate responses to user queries.

### PROGRAM: 

```python 
# Name: Tamilarasan R
# Reg No: 212225040459

from llama_index.core import Settings, SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.agent.workflow import FunctionAgent
from llama_index.core.tools import QueryEngineTool
from llama_index.llms.groq import Groq
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

llm = Groq(
    model="openai/gpt-oss-120b",
    api_key="*********"
)
Settings.llm = llm

Settings.embed_model = HuggingFaceEmbedding(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

papers = [
    "paper1_agentflow.pdf",
    "paper2_sparsecontext.pdf",
    "paper3_verirag.pdf"
]

tools = []

for p in papers:
    docs = SimpleDirectoryReader(input_files=[p]).load_data()
    index = VectorStoreIndex.from_documents(docs)

    name = p.split("/")[-1].replace(".pdf", "")

    tools.append(
        QueryEngineTool.from_defaults(
            index.as_query_engine(similarity_top_k=3),
            name=name,
            description=f"Search and summarize {name}"
        )
    )

agent = FunctionAgent(
    tools=tools,
    llm=llm,
    system_prompt="Answer using the provided research papers."
)

response = await agent.run(
    "Give me a concise summary of AgentFlow and VeriRAG."
)

print(response)
```

### OUTPUT: 
```
**AgentFlow** – A role‑based multi‑agent orchestration framework for autonomous code synthesis. It coordinates several agents, each assigned a distinct role, to collaboratively generate code without human intervention (see “AgentFlow: Role‑Based Multi‑Agent Orchestration for Autonomous Code Synthesis”).

**VeriRAG** – The PDF titled *VeriRAG* (paper3_verirag.pdf) is composed almost entirely of low‑level PDF objects rather than plain‑text content. It defines a custom encoding dictionary with a large list of glyph names (e.g., /g33, /g35, … /g87) that map to individual PDF object references via a **CharProcs** dictionary, and includes several compressed stream objects (FlateDecode). Because the file contains primarily binary PDF structures and lacks readable text, a conventional research‑paper summary cannot be extracted from the available material.
```

### RESULT: Thus, a multidocument retrieval agent was successfully designed and implemented using LlamaIndex and Groq LLM. It retrieves and synthesizes information from multiple research papers and generates concise, relevant responses to user queries.
