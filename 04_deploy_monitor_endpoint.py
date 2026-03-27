# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 4: Deploy & Monitor a Production RAG Endpoint
# MAGIC 
# MAGIC **Module 2, Clip 2 | Duration: ~5 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Register a RAG model in Unity Catalog via MLflow Model Registry
# MAGIC - Create a serving endpoint using Mosaic AI Model Serving
# MAGIC - Configure endpoint settings (compute, scaling, timeout)
# MAGIC - Test the endpoint with Databricks SDK and REST API
# MAGIC - Monitor live metrics: tokens/sec, latency, queue depth
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Completed Module 1 demos (logged RAG chain)
# MAGIC - Unity Catalog enabled workspace
# MAGIC - Model Serving permissions

# COMMAND ----------

# MAGIC %pip install databricks-sdk --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Import Required Libraries

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient
import time
import requests
import json

# Databricks SDK for endpoint management
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import (
    EndpointCoreConfigInput,
    ServedEntityInput,
    AutoCaptureConfigInput
)

print(f"MLflow version: {mlflow.__version__}")

# Initialize clients
mlflow_client = MlflowClient()
w = WorkspaceClient()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Register Model in Unity Catalog
# MAGIC 
# MAGIC First, we'll register our RAG chain model from Module 1 to Unity Catalog.

# COMMAND ----------

# Define Unity Catalog model path
# Format: catalog.schema.model_name
CATALOG = "workspace"  # Using workspace catalog
SCHEMA = "genai_models"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.rag_chain_model"

# Get the current user for experiment path
current_user = spark.sql("SELECT current_user()").collect()[0][0]
EXPERIMENT_NAME = f"/Users/{current_user}/mlflow-genai-course/rag-logging"

# COMMAND ----------

# Find the latest run from our logging demo
mlflow.set_experiment(EXPERIMENT_NAME)
runs = mlflow.search_runs(
    order_by=["start_time DESC"],
    max_results=1
)

if len(runs) == 0:
    print("⚠️ No runs found. Please run Demo 1 first to log a RAG chain.")
else:
    latest_run_id = runs.iloc[0]["run_id"]
    print(f"✅ Found latest run: {latest_run_id}")

# COMMAND ----------

# Register the model to Unity Catalog
model_uri = f"runs:/{latest_run_id}/rag_chain"

# Register with Unity Catalog
registered_model = mlflow.register_model(
    model_uri=model_uri,
    name=MODEL_NAME,
    tags={
        "task": "question-answering",
        "framework": "langchain",
        "course": "mlflow-genai"
    }
)

print(f"✅ Model registered: {MODEL_NAME}")
print(f"   Version: {registered_model.version}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Create Serving Endpoint
# MAGIC 
# MAGIC Now we'll create a Model Serving endpoint using the Databricks SDK.

# COMMAND ----------

# Define endpoint configuration
ENDPOINT_NAME = "rag-chain-endpoint-demo"
MODEL_VERSION = registered_model.version

# Create endpoint configuration
endpoint_config = EndpointCoreConfigInput(
    served_entities=[
        ServedEntityInput(
            entity_name=MODEL_NAME,
            entity_version=MODEL_VERSION,
            workload_size="Small",  # Small, Medium, Large
            workload_type="GPU_SMALL",  # GPU_SMALL, GPU_MEDIUM, GPU_LARGE
            scale_to_zero_enabled=True,
        )
    ],
    auto_capture_config=AutoCaptureConfigInput(
        catalog_name=CATALOG,
        schema_name=SCHEMA,
        table_name_prefix="rag_inference_logs"
    )
)

# COMMAND ----------

# Create or update the endpoint
try:
    # Try to create new endpoint
    endpoint = w.serving_endpoints.create(
        name=ENDPOINT_NAME,
        config=endpoint_config
    )
    print(f"✅ Creating new endpoint: {ENDPOINT_NAME}")
except Exception as e:
    if "already exists" in str(e).lower():
        # Update existing endpoint
        endpoint = w.serving_endpoints.update_config(
            name=ENDPOINT_NAME,
            served_entities=endpoint_config.served_entities,
            auto_capture_config=endpoint_config.auto_capture_config
        )
        print(f"✅ Updating existing endpoint: {ENDPOINT_NAME}")
    else:
        raise e

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Wait for Endpoint to be Ready
# MAGIC 
# MAGIC **⏱️ Note for Recording:** This typically takes 2-5 minutes. 
# MAGIC Consider fast-forwarding or using a pre-deployed endpoint.

# COMMAND ----------

def wait_for_endpoint(endpoint_name, timeout_minutes=10):
    """Wait for endpoint to be ready with status updates."""
    start_time = time.time()
    timeout_seconds = timeout_minutes * 60
    
    print(f"Waiting for endpoint '{endpoint_name}' to be ready...")
    
    while time.time() - start_time < timeout_seconds:
        endpoint = w.serving_endpoints.get(name=endpoint_name)
        state = endpoint.state
        
        if state.ready == "READY":
            print(f"\n✅ Endpoint is READY!")
            return endpoint
        elif state.config_update == "UPDATE_FAILED":
            raise Exception(f"Endpoint update failed: {state}")
        
        # Print progress
        elapsed = int(time.time() - start_time)
        print(f"   Status: {state.ready} | Elapsed: {elapsed}s", end="\r")
        time.sleep(10)
    
    raise TimeoutError(f"Endpoint not ready after {timeout_minutes} minutes")

# Wait for endpoint
ready_endpoint = wait_for_endpoint(ENDPOINT_NAME)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Test Endpoint with Databricks SDK

# COMMAND ----------

# Get endpoint URL
endpoint_url = f"https://{spark.conf.get('spark.databricks.workspaceUrl')}/serving-endpoints/{ENDPOINT_NAME}/invocations"

# Test payload
test_payload = {
    "inputs": [
        {
            "question": "What features does MLflow 3.x provide for generative AI?"
        }
    ]
}

# Test using SDK
response = w.serving_endpoints.query(
    name=ENDPOINT_NAME,
    dataframe_records=test_payload["inputs"]
)

print("✅ SDK Response:")
print(json.dumps(response.as_dict(), indent=2))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Test Endpoint with REST API
# MAGIC 
# MAGIC This demonstrates how external applications can call the endpoint.

# COMMAND ----------

# Get workspace token (for demo purposes - use secrets in production!)
token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().get()

# REST API request
headers = {
    "Authorization": f"Bearer {token}",
    "Content-Type": "application/json"
}

# Make REST API call
rest_response = requests.post(
    endpoint_url,
    headers=headers,
    json=test_payload
)

print("✅ REST API Response:")
print(f"   Status Code: {rest_response.status_code}")
print(f"   Response: {json.dumps(rest_response.json(), indent=2)}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Monitor Endpoint Metrics
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Navigate to Machine Learning > Model Serving in the sidebar
# MAGIC 2. Click on the endpoint name to open details
# MAGIC 3. Show the "Metrics" tab with live dashboard
# MAGIC 4. Point out key metrics:
# MAGIC    - Request rate (requests/second)
# MAGIC    - Latency percentiles (P50, P95, P99)
# MAGIC    - GPU utilization
# MAGIC    - Queue depth
# MAGIC 5. Show the "Logs" tab for debugging

# COMMAND ----------

# Generate some load for metrics visualization
print("Generating test traffic for metrics...")
test_questions = [
    "How does MLflow handle prompt versioning?",
    "What is the benefit of LLM-as-Judge evaluation?",
    "How does Mosaic AI Model Serving scale?",
    "What governance features does Unity Catalog provide?",
    "How does AI Gateway manage costs?"
]

for i, question in enumerate(test_questions):
    payload = {"inputs": [{"question": question}]}
    response = w.serving_endpoints.query(
        name=ENDPOINT_NAME,
        dataframe_records=payload["inputs"]
    )
    print(f"   Query {i+1}/5 complete")
    time.sleep(1)  # Brief pause between requests

print("\n✅ Test traffic generated. Check the Metrics tab in the UI!")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: View Endpoint Configuration

# COMMAND ----------

# Display endpoint configuration
endpoint_details = w.serving_endpoints.get(name=ENDPOINT_NAME)

print("📋 Endpoint Configuration:")
print("-" * 50)
print(f"   Name: {endpoint_details.name}")
print(f"   State: {endpoint_details.state.ready}")
print(f"   Creator: {endpoint_details.creator}")
print(f"   Creation Time: {endpoint_details.creation_timestamp}")

for entity in endpoint_details.config.served_entities:
    print(f"\n   Served Model:")
    print(f"      Entity: {entity.entity_name}")
    print(f"      Version: {entity.entity_version}")
    print(f"      Workload Size: {entity.workload_size}")
    print(f"      Workload Type: {entity.workload_type}")
    print(f"      Scale to Zero: {entity.scale_to_zero_enabled}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9: Batch Inference Alternative (Brief Mention)
# MAGIC 
# MAGIC For offline workloads, consider batch inference instead of real-time serving.

# COMMAND ----------

# Example: Batch inference using the model directly
# (More cost-effective for large-scale offline processing)

batch_questions = spark.createDataFrame([
    ("What is MLflow Tracing?",),
    ("How does AI Gateway handle rate limiting?",),
    ("What is Unity Catalog's role in governance?",)
], ["question"])

print("💡 For large-scale offline processing, use batch inference:")
print("   - Load model with mlflow.pyfunc.load_model()")
print("   - Apply to Spark DataFrame with predict_batch_udf()")
print("   - More cost-effective for processing millions of records")

# Display sample batch data
display(batch_questions)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Register a RAG model in Unity Catalog via MLflow
# MAGIC - ✅ Create a serving endpoint with Databricks SDK
# MAGIC - ✅ Configure compute, scaling, and auto-capture settings
# MAGIC - ✅ Test endpoints with both SDK and REST API
# MAGIC - ✅ Monitor live metrics: latency, throughput, GPU utilization
# MAGIC - ✅ Understand when to use batch vs. real-time inference
# MAGIC 
# MAGIC **Key Insight:** Mosaic AI Model Serving provides serverless, GPU-accelerated 
# MAGIC inference with automatic scaling and pay-per-token pricing.
# MAGIC 
# MAGIC **Next:** AI Gateway – Configure Routes, Limits & Fallbacks
