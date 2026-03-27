# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 6: Registering GenAI Assets in Unity Catalog
# MAGIC 
# MAGIC **Module 4, Clip 1 | Duration: ~3 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Register ML models in Unity Catalog
# MAGIC - Create and version AI functions (prompts)
# MAGIC - Organize assets with catalogs and schemas
# MAGIC - View registered assets in the Catalog Explorer
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Unity Catalog enabled workspace
# MAGIC - CREATE MODEL, CREATE FUNCTION permissions on target schema

# COMMAND ----------

# MAGIC %pip install mlflow --upgrade --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Set Up Unity Catalog Environment

# COMMAND ----------

import mlflow
from mlflow.tracking import MlflowClient

# Configure Unity Catalog as the model registry
mlflow.set_registry_uri("databricks-uc")

# Define the target location in Unity Catalog
CATALOG = "workspace"
SCHEMA = "genai_models"

# Set the full model path
MODEL_NAME = f"{CATALOG}.{SCHEMA}.rag_chain_v1"

print(f"📍 Unity Catalog Location: {MODEL_NAME}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create Catalog and Schema (if needed)
# MAGIC 
# MAGIC **Note:** This requires appropriate permissions.

# COMMAND ----------

# Create catalog if it doesn't exist
spark.sql(f"CREATE CATALOG IF NOT EXISTS {CATALOG}")
spark.sql(f"USE CATALOG {CATALOG}")

# Create schema for models
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}")

# Create schema for functions/prompts
spark.sql("CREATE SCHEMA IF NOT EXISTS genai_prompts")

# Create schema for vector indexes
spark.sql("CREATE SCHEMA IF NOT EXISTS genai_vectors")

print("✅ Unity Catalog structure created:")
print(f"   📁 {CATALOG}")
print(f"      ├── 📁 genai_models")
print(f"      ├── 📁 genai_prompts")
print(f"      └── 📁 genai_vectors")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Register a Model from MLflow to Unity Catalog
# MAGIC 
# MAGIC We'll register the RAG chain we created earlier.

# COMMAND ----------

# Get the latest run from our experiment
EXPERIMENT_NAME = "/Users/{}/mlflow-genai-course/rag-chains".format(
    spark.sql("SELECT current_user()").collect()[0][0]
)

client = MlflowClient()

# Find the experiment
experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
if experiment:
    # Get the latest run
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"],
        max_results=1
    )
    
    if runs:
        latest_run = runs[0]
        print(f"📋 Found latest run: {latest_run.info.run_id}")
        print(f"   Run name: {latest_run.data.tags.get('mlflow.runName', 'N/A')}")
    else:
        print("No runs found in experiment")
        latest_run = None
else:
    print(f"Experiment not found: {EXPERIMENT_NAME}")
    latest_run = None

# COMMAND ----------

# Register the model to Unity Catalog
if latest_run:
    model_uri = f"runs:/{latest_run.info.run_id}/rag_chain"
    
    # Register with Unity Catalog
    registered_model = mlflow.register_model(
        model_uri=model_uri,
        name=MODEL_NAME,
        tags={
            "task": "question-answering",
            "framework": "langchain",
            "owner": spark.sql("SELECT current_user()").collect()[0][0]
        }
    )
    
    print(f"✅ Model registered to Unity Catalog!")
    print(f"   Name: {registered_model.name}")
    print(f"   Version: {registered_model.version}")
else:
    print("⚠️ No model to register - run Demo 1 first")
    print("   Creating a placeholder registration...")
    
    # For demo purposes, show the registration command
    print("""
    # Registration command:
    mlflow.register_model(
        model_uri="runs:/<run_id>/rag_chain",
        name="genai_course.models.rag_chain_v1"
    )
    """)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Add Model Description and Aliases
# MAGIC 
# MAGIC Best practice: Add metadata for discoverability.

# COMMAND ----------

# Update model description
client.update_registered_model(
    name=MODEL_NAME,
    description="""
    RAG Chain for Document Question-Answering
    
    **Purpose:** Answer questions based on retrieved document context
    
    **Components:**
    - Embedding Model: databricks-bge-large-en
    - LLM: databricks-meta-llama-3-3-70b-instruct
    - Vector Store: FAISS (in-memory)
    
    **Input:** Question string
    **Output:** Answer based on document context
    
    **Owner:** GenAI Course Team
    """
)

print("✅ Model description updated")

# COMMAND ----------

# Set model alias for easy reference
try:
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="production",
        version="1"
    )
    print("✅ Alias 'production' set for version 1")
except Exception as e:
    print(f"Note: {e}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Register a Prompt as a Unity Catalog Function
# MAGIC 
# MAGIC Prompts can be versioned and governed as SQL functions.

# COMMAND ----------

# Create a prompt function in Unity Catalog
prompt_sql = """
CREATE OR REPLACE FUNCTION workspace.genai_prompts.rag_qa_prompt(
    context STRING,
    question STRING
)
RETURNS STRING
LANGUAGE SQL
COMMENT 'RAG Question-Answering Prompt Template v1.0'
RETURN CONCAT(
    'You are a helpful AI assistant. Answer the question based only on the provided context.\n\n',
    'Context:\n', context, '\n\n',
    'Question: ', question, '\n\n',
    'Instructions:\n',
    '- Answer only based on the context provided\n',
    '- If the answer is not in the context, say "I don\'t have enough information"\n',
    '- Keep answers concise and factual\n\n',
    'Answer:'
)
"""

spark.sql(prompt_sql)
print("✅ Prompt function created: workspace.genai_prompts.rag_qa_prompt")

# COMMAND ----------

# Test the prompt function
test_result = spark.sql("""
SELECT workspace.genai_prompts.rag_qa_prompt(
    'MLflow 3.x provides native support for generative AI including prompt versioning and tracing.',
    'What features does MLflow 3.x provide?'
) AS formatted_prompt
""").collect()[0][0]

print("📝 Generated Prompt:")
print("-" * 50)
print(test_result)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: View Registered Assets
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Open Catalog Explorer
# MAGIC 2. Navigate to `genai_course` catalog
# MAGIC 3. Show the three schemas (models, prompts, vector_indexes)
# MAGIC 4. Click on the registered model
# MAGIC 5. Show version history, tags, and description
# MAGIC 6. Navigate to the prompt function
# MAGIC 7. Show the function definition and comment

# COMMAND ----------

# List all assets in our catalog
print("📊 Unity Catalog Asset Inventory:")
print("=" * 50)

# List models
print("\n🤖 Registered Models:")
models_df = spark.sql(f"SHOW MODELS IN {CATALOG}.{SCHEMA}")
display(models_df)

# COMMAND ----------

# List functions (prompts)
print("\n📝 Registered Functions (Prompts):")
functions_df = spark.sql(f"SHOW FUNCTIONS IN {CATALOG}.prompts")
display(functions_df)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: Organization Best Practices

# COMMAND ----------

print("""
📚 Unity Catalog Organization Best Practices for GenAI:

RECOMMENDED STRUCTURE:
────────────────────────────────────────────────────
<catalog>
├── models/              # ML/AI models
│   ├── rag_chain_v1
│   ├── embedding_model
│   └── classifier_v2
│
├── prompts/             # Prompt templates as functions
│   ├── rag_qa_prompt
│   ├── summarization_prompt
│   └── classification_prompt
│
├── vector_indexes/      # Vector search indexes
│   ├── documents_index
│   └── products_index
│
└── endpoints/           # Reference to serving endpoints
    └── (tracked via lineage)

NAMING CONVENTIONS:
────────────────────────────────────────────────────
• Models: <purpose>_<version> (e.g., rag_chain_v1)
• Prompts: <task>_prompt (e.g., rag_qa_prompt)
• Indexes: <data_source>_index (e.g., documents_index)

TAGGING STRATEGY:
────────────────────────────────────────────────────
• task: question-answering, summarization, classification
• framework: langchain, llamaindex, custom
• owner: team or individual
• environment: dev, staging, production
• compliance: pii, regulated, public
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Set up Unity Catalog structure for GenAI assets
# MAGIC - ✅ Register ML models from MLflow to Unity Catalog
# MAGIC - ✅ Add descriptions, tags, and aliases to models
# MAGIC - ✅ Create versioned prompt templates as SQL functions
# MAGIC - ✅ Organize assets following best practices
# MAGIC 
# MAGIC **Asset Types in Unity Catalog:**
# MAGIC | Asset Type | Storage Location | Governance |
# MAGIC |------------|------------------|------------|
# MAGIC | Models | `<catalog>.<schema>.<model>` | Full RBAC |
# MAGIC | Prompts | SQL Functions | Full RBAC |
# MAGIC | Vector Indexes | Vector Search | Full RBAC |
# MAGIC | Endpoints | Serving (linked via lineage) | Separate ACLs |
# MAGIC 
# MAGIC **Next:** Access Control → Applying RBAC to GenAI Assets
