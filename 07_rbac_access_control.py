# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 7: Applying RBAC Access Control to GenAI Assets
# MAGIC 
# MAGIC **Module 4, Clip 1b | Duration: ~3 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Understand Unity Catalog permission inheritance
# MAGIC - Grant permissions at catalog, schema, and asset levels
# MAGIC - Apply least-privilege principles to GenAI assets
# MAGIC - Use BROWSE for discoverability vs USE for access
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Completed Demo 6 (Register GenAI Assets)
# MAGIC - Unity Catalog admin or MANAGE permissions

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Understand Permission Hierarchy
# MAGIC 
# MAGIC Unity Catalog uses hierarchical permissions that inherit downward.

# COMMAND ----------

print("""
🔐 Unity Catalog Permission Hierarchy:

    METASTORE (workspace-level)
         │
         ▼
    ┌─────────┐
    │ CATALOG │  ← Grants apply to all schemas below
    └────┬────┘
         │
         ▼
    ┌─────────┐
    │ SCHEMA  │  ← Grants apply to all objects below
    └────┬────┘
         │
         ▼
    ┌─────────────────────────────┐
    │ OBJECTS (Models, Functions, │  ← Most specific grants
    │ Tables, Vector Indexes)     │
    └─────────────────────────────┘

INHERITANCE RULE:
─────────────────────────────────────────────
Permissions granted at a higher level automatically
apply to all objects below (unless explicitly revoked).

Example: GRANT USE SCHEMA → Applies to all models in schema
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Key Permissions for GenAI Assets

# COMMAND ----------

print("""
📋 Key Permissions for GenAI Governance:

CATALOG-LEVEL:
──────────────────────────────────────────────────────────────
Permission     │ Description
──────────────────────────────────────────────────────────────
USE CATALOG    │ Access the catalog (required for any access)
BROWSE         │ See catalog in listings (discoverability)
CREATE SCHEMA  │ Create new schemas in the catalog
──────────────────────────────────────────────────────────────

SCHEMA-LEVEL:
──────────────────────────────────────────────────────────────
Permission     │ Description
──────────────────────────────────────────────────────────────
USE SCHEMA     │ Access objects in the schema
BROWSE         │ See schema in listings
CREATE MODEL   │ Register ML models
CREATE FUNCTION│ Create prompt functions
──────────────────────────────────────────────────────────────

MODEL-LEVEL:
──────────────────────────────────────────────────────────────
Permission     │ Description
──────────────────────────────────────────────────────────────
EXECUTE        │ Load and run inference on the model
APPLY TAG      │ Add/modify tags on the model
MANAGE         │ Full control (delete, grant permissions)
──────────────────────────────────────────────────────────────
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Grant Catalog-Level Access

# COMMAND ----------

# Define our catalog
CATALOG = "workspace"

# Grant USE CATALOG to data science team
# This allows them to access schemas within the catalog
spark.sql(f"""
GRANT USE CATALOG ON CATALOG {CATALOG}
TO `data-science-team`
""")
print("✅ Granted USE CATALOG to data-science-team")

# Grant BROWSE to all users (for discoverability)
spark.sql(f"""
GRANT BROWSE ON CATALOG {CATALOG}
TO `account users`
""")
print("✅ Granted BROWSE to all account users")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Grant Schema-Level Permissions

# COMMAND ----------

# Grant access to models schema for ML engineers
spark.sql(f"""
GRANT USE SCHEMA, CREATE MODEL ON SCHEMA {CATALOG}.genai_models
TO `ml-engineers`
""")
print("✅ Granted USE SCHEMA, CREATE MODEL on models schema to ml-engineers")

# Grant read-only access to models for data scientists
spark.sql(f"""
GRANT USE SCHEMA ON SCHEMA {CATALOG}.genai_models
TO `data-science-team`
""")
print("✅ Granted USE SCHEMA on models schema to data-science-team")

# Grant access to prompts schema for prompt engineers
spark.sql(f"""
GRANT USE SCHEMA, CREATE FUNCTION ON SCHEMA {CATALOG}.genai_prompts
TO `prompt-engineers`
""")
print("✅ Granted USE SCHEMA, CREATE FUNCTION on prompts schema to prompt-engineers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Grant Model-Level Permissions

# COMMAND ----------

MODEL_NAME = f"{CATALOG}.genai_models.rag_chain_v1"

# Grant EXECUTE to allow inference
spark.sql(f"""
GRANT EXECUTE ON MODEL {MODEL_NAME}
TO `data-science-team`
""")
print(f"✅ Granted EXECUTE on {MODEL_NAME} to data-science-team")

# Grant MANAGE to ML engineers for full control
spark.sql(f"""
GRANT MANAGE ON MODEL {MODEL_NAME}
TO `ml-engineers`
""")
print(f"✅ Granted MANAGE on {MODEL_NAME} to ml-engineers")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Grant Function (Prompt) Permissions

# COMMAND ----------

PROMPT_FUNCTION = f"{CATALOG}.genai_prompts.rag_qa_prompt"

# Grant EXECUTE to allow using the prompt
spark.sql(f"""
GRANT EXECUTE ON FUNCTION {PROMPT_FUNCTION}
TO `data-science-team`
""")
print(f"✅ Granted EXECUTE on {PROMPT_FUNCTION} to data-science-team")

# Grant EXECUTE to applications team
spark.sql(f"""
GRANT EXECUTE ON FUNCTION {PROMPT_FUNCTION}
TO `applications-team`
""")
print(f"✅ Granted EXECUTE on {PROMPT_FUNCTION} to applications-team")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: View Current Permissions
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Open Catalog Explorer
# MAGIC 2. Navigate to genai_course catalog
# MAGIC 3. Click on "Permissions" tab
# MAGIC 4. Show the permission hierarchy
# MAGIC 5. Click on a model → Permissions
# MAGIC 6. Show inherited vs explicit permissions

# COMMAND ----------

# Show grants on catalog
print("📋 Permissions on Catalog:")
display(spark.sql(f"SHOW GRANTS ON CATALOG {CATALOG}"))

# COMMAND ----------

# Show grants on models schema
print("📋 Permissions on Models Schema:")
display(spark.sql(f"SHOW GRANTS ON SCHEMA {CATALOG}.genai_models"))

# COMMAND ----------

# Show grants on specific model
print("📋 Permissions on RAG Chain Model:")
try:
    display(spark.sql(f"SHOW GRANTS ON MODEL {MODEL_NAME}"))
except:
    print("Model not found - run Demo 6 first to register the model")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: Least-Privilege Access Pattern

# COMMAND ----------

print("""
🛡️ Least-Privilege Access Pattern for GenAI:

ROLE-BASED ACCESS MATRIX:
═══════════════════════════════════════════════════════════════════════
Role              │ Catalog │ Schema      │ Models    │ Prompts
═══════════════════════════════════════════════════════════════════════
ML Engineers      │ USE     │ USE, CREATE │ MANAGE    │ USE
Prompt Engineers  │ USE     │ USE         │ EXECUTE   │ MANAGE
Data Scientists   │ USE     │ USE         │ EXECUTE   │ EXECUTE
Applications      │ USE     │ USE         │ EXECUTE   │ EXECUTE
All Users         │ BROWSE  │ BROWSE      │ -         │ -
═══════════════════════════════════════════════════════════════════════

KEY PRINCIPLES:
─────────────────────────────────────────────────────
1. BROWSE for discoverability (see what exists)
2. USE for access (actually use the resources)
3. CREATE for producers (who build assets)
4. EXECUTE for consumers (who use assets)
5. MANAGE for owners (full control)
─────────────────────────────────────────────────────

BEST PRACTICES:
─────────────────────────────────────────────────────
• Grant permissions to GROUPS, not individuals
• Use BROWSE widely for discoverability
• Apply CREATE sparingly to prevent sprawl
• Review permissions quarterly
• Document ownership in model tags
─────────────────────────────────────────────────────
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 9: Revoke Permissions (When Needed)

# COMMAND ----------

# Example: Revoke access when team member leaves
# IMPORTANT: Uncomment only when needed

print("""
# Revoke commands (for reference):

# Revoke model access
REVOKE EXECUTE ON MODEL workspace.genai_models.rag_chain_v1
FROM `former-employee@company.com`

# Revoke schema access
REVOKE USE SCHEMA ON SCHEMA genai_course.models
FROM `departing-team`

# Revoke catalog access
REVOKE USE CATALOG ON CATALOG genai_course
FROM `external-contractor`
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Understand Unity Catalog permission hierarchy
# MAGIC - ✅ Grant catalog-level access (USE, BROWSE)
# MAGIC - ✅ Grant schema-level permissions (USE SCHEMA, CREATE MODEL/FUNCTION)
# MAGIC - ✅ Grant object-level permissions (EXECUTE, MANAGE)
# MAGIC - ✅ Apply least-privilege access patterns
# MAGIC 
# MAGIC **Permission Quick Reference:**
# MAGIC | Permission | Use Case |
# MAGIC |------------|----------|
# MAGIC | BROWSE | Discoverability (see in catalog) |
# MAGIC | USE | Access (required to use) |
# MAGIC | EXECUTE | Run inference / call function |
# MAGIC | CREATE | Produce new assets |
# MAGIC | MANAGE | Full ownership control |
# MAGIC 
# MAGIC **Next:** Lineage & Audit → Tracking GenAI Data Flow
