# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 8: Viewing Lineage and Audit Trails for GenAI
# MAGIC 
# MAGIC **Module 4, Clip 2 | Duration: ~3.5 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Understand what lineage captures for GenAI pipelines
# MAGIC - Navigate lineage graphs in the Unity Catalog UI
# MAGIC - Query system tables for audit logs
# MAGIC - Track data flow from source to serving endpoint
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Completed previous demos (models registered, endpoints created)
# MAGIC - Access to system.access tables

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Understand GenAI Lineage Flow
# MAGIC 
# MAGIC Lineage automatically tracks the flow of data through your GenAI pipeline.

# COMMAND ----------

print("""
🔗 GenAI Lineage Flow:

    ┌─────────────┐
    │ Source Data │  (Documents, Tables)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │ Embeddings  │  (Vector representations)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │Vector Index │  (Searchable index)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  RAG Chain  │  (ML Model in UC)
    └──────┬──────┘
           │
           ▼
    ┌─────────────┐
    │  Endpoint   │  (Model Serving)
    └─────────────┘

WHAT LINEAGE CAPTURES:
────────────────────────────────────────────────────
• Which tables feed into embeddings
• Which embeddings power which vector indexes
• Which models use which indexes
• Which endpoints serve which models
• Read/write relationships between all assets
────────────────────────────────────────────────────
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: View Lineage in Unity Catalog UI
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Open Catalog Explorer
# MAGIC 2. Navigate to workspace.genai_models.rag_chain_v1
# MAGIC 3. Click on "Lineage" tab
# MAGIC 4. Show upstream dependencies (what the model reads from)
# MAGIC 5. Show downstream dependencies (what uses the model)
# MAGIC 6. Click on nodes to see details

# COMMAND ----------

# Query to show lineage relationships (if table lineage is available)
print("📊 Querying Model Lineage Information...")
print("-" * 50)

# Note: Full lineage visualization is best viewed in the UI
# This SQL shows how to query lineage programmatically

try:
    lineage_query = """
    SELECT 
        source_table_full_name,
        target_table_full_name,
        source_type,
        target_type
    FROM system.access.table_lineage
    WHERE target_table_full_name LIKE 'workspace.genai_%'
       OR source_table_full_name LIKE 'workspace.genai_%'
    LIMIT 20
    """
    display(spark.sql(lineage_query))
except Exception as e:
    print(f"Note: Table lineage query requires system table access")
    print(f"Use the Catalog Explorer UI for lineage visualization")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Query Audit Logs
# MAGIC 
# MAGIC Unity Catalog logs all access to governed assets.

# COMMAND ----------

# Query audit logs for GenAI asset access
print("📋 Querying Audit Logs for GenAI Assets...")
print("-" * 50)

try:
    audit_query = """
    SELECT 
        event_time,
        user_identity.email as user_email,
        action_name,
        request_params.full_name_arg as asset_name,
        response.status_code,
        source_ip_address
    FROM system.access.audit
    WHERE request_params.full_name_arg LIKE 'workspace.genai_%'
      AND event_date >= current_date() - INTERVAL 7 DAYS
    ORDER BY event_time DESC
    LIMIT 20
    """
    display(spark.sql(audit_query))
except Exception as e:
    print(f"Note: Audit log access requires system.access permissions")
    print("Contact your workspace admin to enable audit log access")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Track Model Version History

# COMMAND ----------

from mlflow.tracking import MlflowClient
import mlflow

mlflow.set_registry_uri("databricks-uc")
client = MlflowClient()

MODEL_NAME = "workspace.genai_models.rag_chain_v1"

print(f"📜 Version History for {MODEL_NAME}:")
print("-" * 50)

try:
    # Get all versions of the model
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    
    for v in versions:
        print(f"\nVersion {v.version}:")
        print(f"  Created: {v.creation_timestamp}")
        print(f"  Status: {v.status}")
        print(f"  Run ID: {v.run_id}")
        if v.aliases:
            print(f"  Aliases: {', '.join(v.aliases)}")
        if v.tags:
            print(f"  Tags: {v.tags}")
except Exception as e:
    print(f"Model not found - run Demo 6 first to register")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: View MLflow Run Lineage
# MAGIC 
# MAGIC MLflow 3.x captures detailed lineage within experiments.

# COMMAND ----------

# Get lineage information from MLflow runs
EXPERIMENT_NAME = "/Users/{}/mlflow-genai-course/rag-chains".format(
    spark.sql("SELECT current_user()").collect()[0][0]
)

print(f"🔬 MLflow Experiment Lineage:")
print("-" * 50)

try:
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["start_time DESC"],
            max_results=5
        )
        
        for run in runs:
            print(f"\nRun: {run.info.run_id[:8]}...")
            print(f"  Name: {run.data.tags.get('mlflow.runName', 'N/A')}")
            print(f"  Started: {run.info.start_time}")
            
            # Show logged artifacts (lineage components)
            artifacts = client.list_artifacts(run.info.run_id)
            if artifacts:
                print(f"  Artifacts: {[a.path for a in artifacts]}")
            
            # Show key parameters (configuration lineage)
            params = run.data.params
            if params:
                print(f"  Key Params: {dict(list(params.items())[:3])}")
except Exception as e:
    print(f"Note: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Endpoint-to-Model Lineage
# MAGIC 
# MAGIC Track which endpoints serve which model versions.

# COMMAND ----------

import mlflow.deployments

deploy_client = mlflow.deployments.get_deploy_client("databricks")

print("🚀 Endpoint-to-Model Mapping:")
print("-" * 50)

try:
    # List serving endpoints
    endpoints = deploy_client.list_endpoints()
    
    for ep in endpoints[:10]:
        name = ep.get('name', 'N/A')
        state = ep.get('state', {}).get('ready', 'Unknown')
        
        # Check if it's serving a Unity Catalog model
        config = ep.get('config', {})
        served_entities = config.get('served_entities', [])
        
        for entity in served_entities:
            entity_name = entity.get('entity_name', '')
            entity_version = entity.get('entity_version', '')
            
            if 'workspace.genai' in entity_name or entity_name:
                print(f"\n  Endpoint: {name}")
                print(f"    State: {state}")
                print(f"    Model: {entity_name}")
                print(f"    Version: {entity_version}")
except Exception as e:
    print(f"Note: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Generate Lineage Report

# COMMAND ----------

# Create a comprehensive lineage summary
print("""
═══════════════════════════════════════════════════════════════════════
                     GENAI PIPELINE LINEAGE REPORT
═══════════════════════════════════════════════════════════════════════

CATALOG: workspace.genai
────────────────────────────────────────────────────────────────────────

DATA SOURCES:
  • Source documents → Chunked and embedded
  • Embedding model: databricks-bge-large-en

VECTOR STORAGE:
  • Vector index: workspace.genai.vector_indexes.documents_index
  • Index type: Delta Sync with managed embeddings

MODELS:
  • RAG Chain: workspace.genai_models.rag_chain_v1
    └── Prompt: workspace.genai.prompts.rag_qa_prompt
    └── LLM: databricks-meta-llama-3-3-70b-instruct
    └── Retriever: Vector search over documents_index

SERVING:
  • Endpoint: rag-chain-endpoint
    └── Model: workspace.genai_models.rag_chain_v1@production
    └── Compute: Serverless GPU

ACCESS CONTROLS:
  • ML Engineers: MANAGE on models
  • Data Scientists: EXECUTE on models
  • Applications: EXECUTE on prompts and models

────────────────────────────────────────────────────────────────────────
                         COMPLIANCE CHECKPOINTS
────────────────────────────────────────────────────────────────────────
✅ All source data governed in Unity Catalog
✅ Model registered with ownership tags
✅ Prompt versioned as SQL function
✅ Endpoint access logged to audit tables
✅ Lineage captured from source to serving
═══════════════════════════════════════════════════════════════════════
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: Query Specific Audit Events

# COMMAND ----------

# Common audit queries for GenAI governance
print("""
📝 Useful Audit Queries for GenAI Governance:

-- Who accessed which models in the last 30 days?
SELECT 
    user_identity.email,
    request_params.full_name_arg as model_name,
    COUNT(*) as access_count,
    MAX(event_time) as last_access
FROM system.access.audit
WHERE action_name IN ('getRegisteredModel', 'getModelVersion')
  AND event_date >= current_date() - INTERVAL 30 DAYS
GROUP BY 1, 2
ORDER BY access_count DESC;

-- Which endpoints were called and by whom?
SELECT 
    user_identity.email,
    request_params.endpoint_name,
    COUNT(*) as call_count,
    AVG(response.execution_time_ms) as avg_latency_ms
FROM system.access.audit
WHERE action_name = 'queryEndpoint'
  AND event_date >= current_date() - INTERVAL 7 DAYS
GROUP BY 1, 2;

-- Track model permission changes
SELECT 
    event_time,
    user_identity.email as granted_by,
    action_name,
    request_params
FROM system.access.audit
WHERE action_name IN ('grantPermission', 'revokePermission')
  AND request_params.full_name_arg LIKE 'workspace.genai_%'
ORDER BY event_time DESC;
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Understand what lineage captures for GenAI pipelines
# MAGIC - ✅ Navigate lineage graphs in Unity Catalog UI
# MAGIC - ✅ Query system audit tables for access logs
# MAGIC - ✅ Track model version history and endpoint mappings
# MAGIC - ✅ Generate lineage reports for compliance
# MAGIC 
# MAGIC **Lineage Coverage:**
# MAGIC | Component | Tracked By |
# MAGIC |-----------|-----------|
# MAGIC | Source Data | Unity Catalog lineage |
# MAGIC | Embeddings | Vector Search metadata |
# MAGIC | Vector Index | Unity Catalog |
# MAGIC | ML Model | MLflow + Unity Catalog |
# MAGIC | Prompts | SQL Function versioning |
# MAGIC | Endpoints | Serving logs + Audit |
# MAGIC 
# MAGIC **Key Audit Tables:**
# MAGIC - `system.access.audit` - All access events
# MAGIC - `system.access.table_lineage` - Data flow relationships
# MAGIC 
# MAGIC **Course Complete!** 🎉
# MAGIC 
# MAGIC You've learned the full stack for GenAI governance:
# MAGIC 1. MLflow for experiment tracking and model logging
# MAGIC 2. Model Serving for scalable deployment
# MAGIC 3. AI Gateway for unified access and cost control
# MAGIC 4. Unity Catalog for governance, access control, and lineage
