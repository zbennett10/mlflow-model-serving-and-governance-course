# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 3: MLflow Tracing – Find & Fix Failing Queries
# MAGIC 
# MAGIC **Module 1, Clip 3 | Duration: ~3.5 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Enable autologging with tracing in a notebook
# MAGIC - Run queries against a RAG chain (including one that fails)
# MAGIC - Navigate the Tracing UI to find the trace hierarchy
# MAGIC - Identify retrieval recall issues (wrong chunks returned)
# MAGIC - Apply a fix and verify the improvement
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Databricks Runtime 17.3 LTS
# MAGIC - MLflow 3.0.1+ with tracing enabled

# COMMAND ----------

# MAGIC %pip install langchain==0.2.16 langchain-community==0.2.17 faiss-cpu --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Enable MLflow Tracing with Autologging

# COMMAND ----------

import mlflow
import mlflow.langchain
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import DatabricksEmbeddings
from langchain_community.chat_models import ChatDatabricks
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document

# Enable MLflow autologging with tracing
mlflow.langchain.autolog(log_traces=True)

print("✅ MLflow autologging with tracing enabled!")
print(f"   MLflow version: {mlflow.__version__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create a RAG Chain with Sample Documents
# MAGIC 
# MAGIC We'll create documents with some intentional retrieval challenges.

# COMMAND ----------

# Create documents - note the subtle differences that can cause retrieval issues
documents = [
    Document(
        page_content="Databricks Unity Catalog provides centralized governance for data and AI assets. It supports fine-grained access control, data lineage tracking, and audit logging.",
        metadata={"source": "unity_catalog_docs", "page": 1, "topic": "governance"}
    ),
    Document(
        page_content="MLflow on Databricks offers experiment tracking, model registry, and model serving capabilities. MLflow 3.x adds prompt versioning and LLM evaluation.",
        metadata={"source": "mlflow_docs", "page": 1, "topic": "mlflow"}
    ),
    Document(
        page_content="Model Serving endpoints support both CPU and GPU workloads. Configure autoscaling based on request queue depth or CPU utilization.",
        metadata={"source": "serving_docs", "page": 5, "topic": "serving"}
    ),
    Document(
        page_content="Vector Search in Databricks enables semantic similarity search. Create vector indexes using Delta Sync or Direct Vector Access.",
        metadata={"source": "vector_docs", "page": 1, "topic": "vector_search"}
    ),
    Document(
        page_content="AI Gateway routes requests to foundation models. It supports rate limiting, spend caps, and automatic failover between providers.",
        metadata={"source": "gateway_docs", "page": 3, "topic": "ai_gateway"}
    ),
    # Intentionally similar document that might cause confusion
    Document(
        page_content="The Databricks platform provides unified analytics for data engineering and data science workflows.",
        metadata={"source": "platform_docs", "page": 1, "topic": "platform"}
    ),
]

# Create vector store with embeddings
embeddings = DatabricksEmbeddings(endpoint="databricks-bge-large-en")
vectorstore = FAISS.from_documents(documents, embeddings)

# Create retriever with small k (potential issue!)
retriever_small_k = vectorstore.as_retriever(search_kwargs={"k": 1})

print(f"✅ Created vector store with {len(documents)} documents")
print(f"⚠️  Retriever configured with k=1 (potential recall issue)")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Build the RAG Chain

# COMMAND ----------

# Create LLM
llm = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.1
)

# Create prompt template
prompt = PromptTemplate(
    template="""Answer the question based only on the following context:

Context: {context}

Question: {question}

If you cannot answer the question based on the context, say "I cannot answer this based on the provided context."

Answer:""",
    input_variables=["context", "question"]
)

# Build RAG chain with small k retriever
rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever_small_k,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

print("✅ RAG chain created with k=1 retriever")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Run Test Queries (Including One That Fails)
# MAGIC 
# MAGIC We'll run several queries to generate traces, including one that will fail due to poor retrieval.

# COMMAND ----------

# Set up experiment for tracing
EXPERIMENT_NAME = "/Users/{}/mlflow-genai-course/tracing-demo".format(
    spark.sql("SELECT current_user()").collect()[0][0]
)
mlflow.set_experiment(EXPERIMENT_NAME)

# COMMAND ----------

# Query 1: Should work well
print("=" * 60)
print("Query 1: What governance features does Unity Catalog provide?")
print("=" * 60)

result1 = rag_chain.invoke({"query": "What governance features does Unity Catalog provide?"})
print(f"Answer: {result1['result']}")
print(f"Source: {result1['source_documents'][0].metadata}")

# COMMAND ----------

# Query 2: Should work well
print("=" * 60)
print("Query 2: How do I configure autoscaling for Model Serving?")
print("=" * 60)

result2 = rag_chain.invoke({"query": "How do I configure autoscaling for Model Serving?"})
print(f"Answer: {result2['result']}")
print(f"Source: {result2['source_documents'][0].metadata}")

# COMMAND ----------

# Query 3: THIS WILL LIKELY FAIL - retriever might return wrong context
print("=" * 60)
print("Query 3: What rate limiting features does AI Gateway provide?")
print("=" * 60)

result3 = rag_chain.invoke({"query": "What rate limiting features does AI Gateway provide?"})
print(f"Answer: {result3['result']}")
print(f"Source: {result3['source_documents'][0].metadata}")

# Check if the right document was retrieved
if result3['source_documents'][0].metadata['topic'] != 'ai_gateway':
    print("\n⚠️ RETRIEVAL ISSUE DETECTED!")
    print(f"   Expected topic: 'ai_gateway'")
    print(f"   Retrieved topic: '{result3['source_documents'][0].metadata['topic']}'")

# COMMAND ----------

# Query 4: Another query that might have issues
print("=" * 60)
print("Query 4: How does MLflow support prompt versioning?")
print("=" * 60)

result4 = rag_chain.invoke({"query": "How does MLflow support prompt versioning?"})
print(f"Answer: {result4['result']}")
print(f"Source: {result4['source_documents'][0].metadata}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Navigate the Tracing UI
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Click "Experiments" in the left sidebar
# MAGIC 2. Open the tracing-demo experiment
# MAGIC 3. Click on "Traces" tab
# MAGIC 4. Open each trace and examine:
# MAGIC    - The span hierarchy (retriever → llm)
# MAGIC    - Input/output at each step
# MAGIC    - Latency breakdown
# MAGIC 5. Find the failing query trace
# MAGIC 6. Show the retriever returned wrong context

# COMMAND ----------

# Print trace IDs for easy navigation
print("\n🔍 Trace Navigation Guide:")
print("=" * 60)
print(f"Experiment: {EXPERIMENT_NAME}")
print("\nTraces generated:")
print("  1. Unity Catalog governance query ✅")
print("  2. Model Serving autoscaling query ✅")
print("  3. AI Gateway rate limiting query ⚠️ (check retrieval)")
print("  4. MLflow prompt versioning query ✅")
print("\n💡 In the Tracing UI, look for:")
print("   - Span timing to identify slow steps")
print("   - Retriever output to verify correct documents")
print("   - LLM input to see what context was provided")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Fix the Retrieval Issue
# MAGIC 
# MAGIC The fix is simple: increase `k` to retrieve more relevant documents.

# COMMAND ----------

# Create improved retriever with k=3
retriever_improved = vectorstore.as_retriever(search_kwargs={"k": 3})

# Rebuild RAG chain with improved retriever
rag_chain_improved = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=retriever_improved,
    chain_type_kwargs={"prompt": prompt},
    return_source_documents=True
)

print("✅ Improved RAG chain created with k=3 retriever")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Verify the Improvement

# COMMAND ----------

# Re-run the failing query with improved chain
print("=" * 60)
print("Re-running Query 3 with improved retriever (k=3):")
print("Query: What rate limiting features does AI Gateway provide?")
print("=" * 60)

result3_fixed = rag_chain_improved.invoke({"query": "What rate limiting features does AI Gateway provide?"})
print(f"\nAnswer: {result3_fixed['result']}")
print(f"\nSources retrieved:")
for i, doc in enumerate(result3_fixed['source_documents']):
    print(f"  {i+1}. Topic: {doc.metadata['topic']}")

# Verify correct document was retrieved
ai_gateway_found = any(
    doc.metadata['topic'] == 'ai_gateway' 
    for doc in result3_fixed['source_documents']
)

if ai_gateway_found:
    print("\n✅ SUCCESS! AI Gateway document now retrieved correctly.")
else:
    print("\n❌ Still missing AI Gateway document - may need larger k or better embeddings")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: Compare Traces
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Open the new trace from the improved query
# MAGIC 2. Compare retriever output with the original failing query
# MAGIC 3. Show that k=3 retrieves the correct AI Gateway document
# MAGIC 4. Highlight the latency difference (slightly higher due to more docs)

# COMMAND ----------

# Summary of the fix
print("\n📊 Fix Summary:")
print("=" * 60)
print("Problem: k=1 retriever missed relevant documents")
print("Solution: Increased k to 3 for better recall")
print("Trade-off: Slightly higher latency, but much better accuracy")
print("\nBest Practices:")
print("  • Start with k=3-5 for most RAG applications")
print("  • Use tracing to identify retrieval issues")
print("  • Balance recall vs. context window limits")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Enable MLflow autologging with tracing
# MAGIC - ✅ Run queries and generate traces automatically
# MAGIC - ✅ Navigate the Tracing UI to examine span hierarchy
# MAGIC - ✅ Identify retrieval recall issues in traces
# MAGIC - ✅ Apply fixes (increasing k) and verify improvement
# MAGIC 
# MAGIC **Key Insight:** Tracing reveals issues that would otherwise take hours to debug. Always check retriever output when answers seem wrong!
# MAGIC 
# MAGIC **Next Module:** Zero-Downtime Model Serving for Generative AI
