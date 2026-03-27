# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 2: Evaluating GenAI Outputs with LLM-as-Judge
# MAGIC 
# MAGIC **Module 1, Clip 2b | Duration: ~2.5 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Run `mlflow.evaluate()` with custom LLM judge
# MAGIC - Configure evaluation metrics (relevance, groundedness, toxicity)
# MAGIC - View logged cost/token metrics in MLflow UI
# MAGIC - Compare two runs side-by-side for output quality
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Completed Demo 1 (Logging RAG Chains)
# MAGIC - MLflow 3.0.1+

# COMMAND ----------

# MAGIC %pip install langchain==0.2.16 langchain-community==0.2.17 faiss-cpu --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Import Required Libraries

# COMMAND ----------

import mlflow
import mlflow.evaluate
import pandas as pd
from mlflow.metrics.genai import relevance, faithfulness, toxicity
from mlflow.metrics.genai.model_utils import score_model_on_payload

# Verify MLflow version supports evaluation
print(f"MLflow version: {mlflow.__version__}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Prepare Evaluation Dataset
# MAGIC 
# MAGIC We'll create a dataset with questions, contexts, and ground truth answers.

# COMMAND ----------

# Create evaluation dataset
eval_data = pd.DataFrame({
    "question": [
        "What features does MLflow 3.x provide for generative AI?",
        "How does Mosaic AI Model Serving handle scaling?",
        "What governance capabilities does Unity Catalog provide?",
        "How does AI Gateway help with cost management?"
    ],
    "context": [
        "MLflow 3.x introduces native support for generative AI workflows including prompt versioning, LLM-as-Judge evaluation, and real-time tracing for RAG pipelines.",
        "Mosaic AI Model Serving provides serverless GPU infrastructure with continuous batching, autoscaling, and pay-per-token pricing for LLM inference.",
        "Unity Catalog governs AI assets including models, prompts, vector indexes, and serving endpoints with full lineage tracking and RBAC.",
        "AI Gateway provides unified access to foundation models from multiple providers with rate limiting, spend caps, and automatic fallback routing."
    ],
    "ground_truth": [
        "MLflow 3.x provides prompt versioning, LLM-as-Judge evaluation, and real-time tracing for RAG pipelines.",
        "Model Serving handles scaling through serverless infrastructure with continuous batching and autoscaling.",
        "Unity Catalog provides governance through full lineage tracking, RBAC, and asset management for models, prompts, and endpoints.",
        "AI Gateway helps with cost management through rate limiting, spend caps, and unified billing across providers."
    ]
})

print(f"Evaluation dataset created with {len(eval_data)} examples")
display(eval_data)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Define the Model to Evaluate
# MAGIC 
# MAGIC We'll create a simple RAG model function for evaluation.

# COMMAND ----------

from langchain_community.chat_models import ChatDatabricks
from langchain.prompts import PromptTemplate

# Create the LLM
llm = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.1
)

# Simple RAG prompt
rag_prompt = PromptTemplate(
    template="""Answer the question based on the context provided.

Context: {context}

Question: {question}

Answer:""",
    input_variables=["context", "question"]
)

def rag_model(inputs):
    """Simple RAG model for evaluation."""
    results = []
    for _, row in inputs.iterrows():
        prompt = rag_prompt.format(
            context=row["context"],
            question=row["question"]
        )
        response = llm.invoke(prompt)
        results.append(response.content)
    return results

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Run MLflow Evaluation with LLM-as-Judge
# MAGIC 
# MAGIC This is where the magic happens! MLflow will use an LLM to score our outputs.

# COMMAND ----------

# Set up the experiment
EXPERIMENT_NAME = "/Users/{}/mlflow-genai-course/llm-evaluation".format(
    spark.sql("SELECT current_user()").collect()[0][0]
)
mlflow.set_experiment(EXPERIMENT_NAME)

# COMMAND ----------

# Run evaluation with MLflow
with mlflow.start_run(run_name="rag-evaluation-v1") as run:
    
    # Generate predictions
    eval_data["predictions"] = rag_model(eval_data)
    
    # Run evaluation with built-in GenAI metrics
    results = mlflow.evaluate(
        data=eval_data,
        predictions="predictions",
        targets="ground_truth",
        model_type="question-answering",
        evaluators="default",
        extra_metrics=[
            # Custom GenAI metrics using LLM-as-Judge
            relevance(model="endpoints:/databricks-meta-llama-3-3-70b-instruct"),
            faithfulness(model="endpoints:/databricks-meta-llama-3-3-70b-instruct"),
        ],
        evaluator_config={
            "col_mapping": {
                "inputs": "question",
                "context": "context",
            }
        }
    )
    
    # Log additional parameters
    mlflow.log_param("model_endpoint", "databricks-meta-llama-3-3-70b-instruct")
    mlflow.log_param("temperature", 0.1)
    mlflow.log_param("num_examples", len(eval_data))
    
    print(f"Evaluation complete! Run ID: {run.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: View Evaluation Results
# MAGIC 
# MAGIC Let's examine the metrics and per-example scores.

# COMMAND ----------

# Display aggregate metrics
print("📊 Aggregate Metrics:")
print("-" * 40)
for metric, value in results.metrics.items():
    if isinstance(value, float):
        print(f"  {metric}: {value:.4f}")
    else:
        print(f"  {metric}: {value}")

# COMMAND ----------

# Display per-example results
print("\n📝 Per-Example Results:")
display(results.tables["eval_results_table"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Compare Two Model Configurations
# MAGIC 
# MAGIC Let's run a second evaluation with different settings to compare.

# COMMAND ----------

# Create a second model with higher temperature (less accurate but more creative)
llm_creative = ChatDatabricks(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    temperature=0.7  # Higher temperature
)

def rag_model_creative(inputs):
    """RAG model with higher temperature."""
    results = []
    for _, row in inputs.iterrows():
        prompt = rag_prompt.format(
            context=row["context"],
            question=row["question"]
        )
        response = llm_creative.invoke(prompt)
        results.append(response.content)
    return results

# Run second evaluation
with mlflow.start_run(run_name="rag-evaluation-v2-creative") as run2:
    
    eval_data_v2 = eval_data.copy()
    eval_data_v2["predictions"] = rag_model_creative(eval_data_v2)
    
    results_v2 = mlflow.evaluate(
        data=eval_data_v2,
        predictions="predictions",
        targets="ground_truth",
        model_type="question-answering",
        evaluators="default",
        extra_metrics=[
            relevance(model="endpoints:/databricks-meta-llama-3-3-70b-instruct"),
            faithfulness(model="endpoints:/databricks-meta-llama-3-3-70b-instruct"),
        ],
        evaluator_config={
            "col_mapping": {
                "inputs": "question",
                "context": "context",
            }
        }
    )

    mlflow.log_param("model_endpoint", "databricks-meta-llama-3-3-70b-instruct")
    mlflow.log_param("temperature", 0.7)  # Different temperature
    mlflow.log_param("num_examples", len(eval_data_v2))
    
    print(f"Second evaluation complete! Run ID: {run2.info.run_id}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Side-by-Side Comparison
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Open MLflow Experiments UI
# MAGIC 2. Select both runs using checkboxes
# MAGIC 3. Click "Compare" button
# MAGIC 4. Show metrics comparison (relevance, faithfulness scores)
# MAGIC 5. Highlight that lower temperature = higher accuracy for factual QA
# MAGIC 6. Show the logged parameters side-by-side

# COMMAND ----------

# Print comparison summary
print("📊 Comparison Summary:")
print("-" * 50)
print(f"{'Metric':<25} {'v1 (temp=0.1)':<15} {'v2 (temp=0.7)':<15}")
print("-" * 50)

for metric in results.metrics:
    if metric in results_v2.metrics:
        v1 = results.metrics[metric]
        v2 = results_v2.metrics[metric]
        if isinstance(v1, float) and isinstance(v2, float):
            print(f"{metric:<25} {v1:<15.4f} {v2:<15.4f}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Prepare evaluation datasets with questions, context, and ground truth
# MAGIC - ✅ Run `mlflow.evaluate()` with LLM-as-Judge metrics
# MAGIC - ✅ Configure relevance and faithfulness evaluation
# MAGIC - ✅ View aggregate and per-example evaluation results
# MAGIC - ✅ Compare two model configurations side-by-side
# MAGIC 
# MAGIC **Key Insight:** Lower temperature settings produce more accurate, factual responses for QA tasks.
# MAGIC 
# MAGIC **Next:** MLflow Tracing – Find & Fix Failing Queries
