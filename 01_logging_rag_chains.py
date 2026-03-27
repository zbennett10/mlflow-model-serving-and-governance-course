# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 1: Logging RAG Chains with MLflow
# MAGIC
# MAGIC **Module 1, Clip 2 | Duration: ~3 minutes**
# MAGIC
# MAGIC In this demo, you'll learn how to:
# MAGIC - Create explicit MLflow runs in a notebook
# MAGIC - Log prompt templates with versioning
# MAGIC - Log input examples for model signature inference
# MAGIC - Call `mlflow.langchain.log_model()` with Logged Models
# MAGIC - View logged artifacts in the MLflow UI
# MAGIC
# MAGIC **Prerequisites:**
# MAGIC - Databricks Runtime 17.3 LTS
# MAGIC - MLflow 3.0.1+
# MAGIC - Unity Catalog enabled workspace

# COMMAND ----------

# MAGIC %pip install langchain==0.2.16 langchain-community==0.2.17 faiss-cpu --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Import Required Libraries

# COMMAND ----------

import mlflow
import mlflow.langchain
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DatabricksEmbeddings
from langchain_community.chat_models import ChatDatabricks
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
import json

# Verify MLflow version
print(f"MLflow version: {mlflow.__version__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Set Up the MLflow Experiment
# MAGIC 
# MAGIC We'll create an experiment to organize our RAG chain runs.

# COMMAND ----------

# Set experiment name (customize for your catalog)
EXPERIMENT_NAME = "/Users/{}/mlflow-genai-course/rag-chain-logging".format(
    spark.sql("SELECT current_user()").collect()[0][0]
)

# Create or get the experiment
mlflow.set_experiment(EXPERIMENT_NAME)
print(f"Experiment set to: {EXPERIMENT_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Create Sample Documents and Vector Store
# MAGIC 
# MAGIC For this demo, we'll create a simple in-memory vector store with sample documents.

# COMMAND ----------

# Sample documents about Databricks GenAI features
sample_docs = [
    Document(
        page_content="MLflow 3.x introduces native support for generative AI workflows including prompt versioning, LLM-as-Judge evaluation, and real-time tracing for RAG pipelines.",
        metadata={"source": "databricks_docs", "topic": "mlflow", "version": "3.x"}
    ),
    Document(
        page_content="Mosaic AI Model Serving provides serverless GPU infrastructure with continuous batching, autoscaling, and pay-per-token pricing for LLM inference.",
        metadata={"source": "databricks_docs", "topic": "model_serving", "version": "2024"}
    ),
    Document(
        page_content="Unity Catalog governs AI assets including models, prompts, vector indexes, and serving endpoints with full lineage tracking and RBAC.",
        metadata={"source": "databricks_docs", "topic": "governance", "version": "2024"}
    ),
    Document(
        page_content="AI Gateway provides unified access to foundation models from multiple providers with rate limiting, spend caps, and automatic fallback routing.",
        metadata={"source": "databricks_docs", "topic": "ai_gateway", "version": "2024"}
    ),
]

print(f"Created {len(sample_docs)} sample documents")

# COMMAND ----------

# Create embeddings and vector store
embeddings = DatabricksEmbeddings(endpoint="databricks-bge-large-en")
vectorstore = FAISS.from_documents(sample_docs, embeddings)
retriever = vectorstore.as_retriever(search_kwargs={"k": 2})

print("Vector store created successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Create the RAG Chain with Prompt Template
# MAGIC 
# MAGIC We'll create a versioned prompt template and build our RAG chain.

# COMMAND ----------

# Define a versioned prompt template
PROMPT_VERSION = "v1.0"
PROMPT_TEMPLATE = """You are a helpful assistant for Databricks GenAI features.
Use the following context to answer the question. If you don't know the answer, say so.

Context:
{context}

Question: {question}

Answer:"""

# Create the prompt template
prompt = PromptTemplate(
    template=PROMPT_TEMPLATE,
    input_variables=["context", "question"]
)

# Create the LLM
llm = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.1
)

# Build the RAG chain
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

print("RAG chain created successfully!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Log the RAG Chain with MLflow
# MAGIC 
# MAGIC Now we'll create an explicit MLflow run and log our RAG chain with all metadata.

# COMMAND ----------

# Define input example for signature inference
input_example = {
    "query": "What features does MLflow 3.x provide for generative AI?"
}

# Define model metadata
model_metadata = {
    "prompt_version": PROMPT_VERSION,
    "prompt_template": PROMPT_TEMPLATE,
    "embedding_model": "databricks-bge-large-en",
    "llm_endpoint": "databricks-meta-llama-3-3-70b-instruct",
    "retriever_k": 2,
    "temperature": 0.1
}

# COMMAND ----------

# Start an explicit MLflow run
with mlflow.start_run(run_name="rag-chain-demo-v1") as run:
    
    # Log parameters
    mlflow.log_param("prompt_version", PROMPT_VERSION)
    mlflow.log_param("embedding_model", "databricks-bge-large-en")
    mlflow.log_param("llm_endpoint", "databricks-meta-llama-3-3-70b-instruct")
    mlflow.log_param("retriever_k", 2)
    mlflow.log_param("temperature", 0.1)
    
    # Log the prompt template as an artifact
    with open("/tmp/prompt_template.txt", "w") as f:
        f.write(PROMPT_TEMPLATE)
    mlflow.log_artifact("/tmp/prompt_template.txt", "prompts")
    
    # Log model metadata
    mlflow.log_dict(model_metadata, "model_metadata.json")
    
    # Log the RAG chain with LangChain flavor
    model_info = mlflow.langchain.log_model(
        rag_chain,
        artifact_path="rag_chain",
        input_example=input_example,
        registered_model_name=None  # We'll register later in Unity Catalog
    )
    
    # Log tags for discoverability
    mlflow.set_tag("model_type", "rag_chain")
    mlflow.set_tag("framework", "langchain")
    mlflow.set_tag("use_case", "document_qa")
    
    print(f"Run ID: {run.info.run_id}")
    print(f"Model URI: {model_info.model_uri}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Verify the Logged Model
# MAGIC 
# MAGIC Let's load the model back and verify it works correctly.

# COMMAND ----------

# Load the logged model
loaded_model = mlflow.langchain.load_model(model_info.model_uri)

# Test the loaded model
test_query = "What does Unity Catalog provide for AI governance?"
result = loaded_model.invoke({"query": test_query})

print(f"Query: {test_query}")
print(f"\nAnswer: {result['result']}")
print(f"\nSources: {[doc.metadata['topic'] for doc in result['source_documents']]}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: View in MLflow UI
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Click "Experiments" in the left sidebar
# MAGIC 2. Navigate to the experiment we created
# MAGIC 3. Click on the run to view details
# MAGIC 4. Show the logged parameters and tags
# MAGIC 5. Explore the artifacts (prompts folder, model_metadata.json)
# MAGIC 6. Show the model signature inferred from input_example
# MAGIC 7. Demonstrate the model can be registered to Unity Catalog

# COMMAND ----------

# Print the experiment URL for easy navigation
experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
print(f"\n🔗 View this run in MLflow UI:")
print(f"   Experiment: {EXPERIMENT_NAME}")
print(f"   Run ID: {run.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Create explicit MLflow runs with `mlflow.start_run()`
# MAGIC - ✅ Log prompt templates with versioning
# MAGIC - ✅ Log input examples for automatic signature inference
# MAGIC - ✅ Use `mlflow.langchain.log_model()` to log RAG chains
# MAGIC - ✅ View logged artifacts and metadata in the MLflow UI
# MAGIC 
# MAGIC **Next:** Evaluating GenAI Outputs with LLM-as-Judge
