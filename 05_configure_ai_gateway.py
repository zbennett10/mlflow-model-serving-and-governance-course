# Databricks notebook source
# MAGIC %md
# MAGIC # Demo 5: Configuring Mosaic AI Gateway Routes
# MAGIC 
# MAGIC **Module 3, Clip 2 | Duration: ~4 minutes**
# MAGIC 
# MAGIC In this demo, you'll learn how to:
# MAGIC - Create AI Gateway routes for different use cases
# MAGIC - Configure rate limiting and spend caps
# MAGIC - Set up automatic fallback routing
# MAGIC - Test routes with the Python SDK
# MAGIC 
# MAGIC **Prerequisites:**
# MAGIC - Workspace admin or AI Gateway permissions
# MAGIC - Access to foundation model endpoints

# COMMAND ----------

# MAGIC %pip install mlflow --quiet
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 1: Understand AI Gateway Concepts
# MAGIC
# MAGIC AI Gateway provides:
# MAGIC - **Unified Access**: Single interface to multiple LLM providers
# MAGIC - **Cost Control**: Rate limiting, spend caps, usage tracking
# MAGIC - **Reliability**: Automatic fallback between models
# MAGIC - **Security**: Credential management, PII filtering

# COMMAND ----------

import mlflow.deployments

# Get the deployments client for AI Gateway
client = mlflow.deployments.get_deploy_client("databricks")

# List existing routes/endpoints
print("📋 Available AI Gateway Endpoints:")
print("-" * 50)
endpoints = client.list_endpoints()
for ep in endpoints[:10]:  # Show first 10
    print(f"  • {ep.get('name', 'N/A')}: {ep.get('endpoint_type', 'N/A')}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 2: Create a Premium Route (High-Quality)
# MAGIC 
# MAGIC This route uses the most capable model for complex tasks.

# COMMAND ----------

# Define premium route configuration
premium_route_config = {
    "name": "genai-course-premium",
    "config": {
        "served_entities": [
            {
                "external_model": {
                    "name": "gpt-4o",
                    "provider": "openai",
                    "task": "llm/v1/chat",
                    "openai_config": {
                        "openai_api_key": "{{secrets/genai-course/openai-api-key}}"
                    }
                }
            }
        ],
        "rate_limits": [
            {
                "key": "user",
                "renewal_period": "minute",
                "calls": 20  # 20 requests per user per minute
            }
        ]
    }
}

print("📝 Premium Route Configuration:")
print(f"   Model: GPT-4o (OpenAI)")
print(f"   Rate Limit: 20 requests/user/minute")
print(f"   Use Case: Complex reasoning, high-stakes tasks")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 3: Create a Cost-Optimized Route
# MAGIC 
# MAGIC This route uses a smaller, faster model for simpler tasks.

# COMMAND ----------

# Define cost-optimized route configuration
cost_route_config = {
    "name": "genai-course-cost-optimized",
    "config": {
        "served_entities": [
            {
                "external_model": {
                    "name": "gpt-4o-mini",
                    "provider": "openai",
                    "task": "llm/v1/chat",
                    "openai_config": {
                        "openai_api_key": "{{secrets/genai-course/openai-api-key}}"
                    }
                }
            }
        ],
        "rate_limits": [
            {
                "key": "user",
                "renewal_period": "minute",
                "calls": 100  # Higher limit for cheaper model
            }
        ]
    }
}

print("📝 Cost-Optimized Route Configuration:")
print(f"   Model: GPT-4o-mini (OpenAI)")
print(f"   Rate Limit: 100 requests/user/minute")
print(f"   Use Case: Simple tasks, high volume")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 4: Create a Fallback Route with Multiple Models
# MAGIC 
# MAGIC This route automatically fails over if the primary model is unavailable.

# COMMAND ----------

# Define fallback route configuration
fallback_route_config = {
    "name": "genai-course-fallback",
    "config": {
        "served_entities": [
            {
                # Primary: Databricks-hosted model
                "external_model": {
                    "name": "databricks-meta-llama-3-3-70b-instruct",
                    "provider": "databricks-model-serving",
                    "task": "llm/v1/chat"
                }
            },
            {
                # Fallback: OpenAI
                "external_model": {
                    "name": "gpt-4o-mini",
                    "provider": "openai",
                    "task": "llm/v1/chat",
                    "openai_config": {
                        "openai_api_key": "{{secrets/genai-course/openai-api-key}}"
                    }
                }
            }
        ],
        "traffic_config": {
            "routes": [
                {"served_entity_name": "databricks-meta-llama-3-3-70b-instruct", "traffic_percentage": 100},
                {"served_entity_name": "gpt-4o-mini", "traffic_percentage": 0}  # Failover only
            ]
        }
    }
}

print("📝 Fallback Route Configuration:")
print(f"   Primary: Llama 3.1 70B (Databricks)")
print(f"   Fallback: GPT-4o-mini (OpenAI)")
print(f"   Traffic: 100% to primary, failover to secondary")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 5: Create Routes via API (Demo Mode)
# MAGIC 
# MAGIC In a production environment, you would create these routes.
# MAGIC For this demo, we'll show the API calls without executing them.

# COMMAND ----------

# IMPORTANT: Uncomment to actually create routes (requires admin permissions)
# These are shown for educational purposes

print("🔧 Route Creation Commands (for reference):")
print("-" * 50)

print("""
# Create premium route
client.create_endpoint(
    name="genai-course-premium",
    config=premium_route_config["config"]
)

# Create cost-optimized route  
client.create_endpoint(
    name="genai-course-cost-optimized",
    config=cost_route_config["config"]
)

# Create fallback route
client.create_endpoint(
    name="genai-course-fallback",
    config=fallback_route_config["config"]
)
""")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 6: Test an AI Gateway Route
# MAGIC 
# MAGIC Let's query an existing foundation model endpoint through AI Gateway.

# COMMAND ----------

# Test with existing Databricks foundation model endpoint
response = client.predict(
    endpoint="databricks-meta-llama-3-3-70b-instruct",
    inputs={
        "messages": [
            {"role": "system", "content": "You are a helpful AI assistant."},
            {"role": "user", "content": "What are the benefits of using AI Gateway for LLM access?"}
        ],
        "max_tokens": 200,
        "temperature": 0.7
    }
)

print("🤖 AI Gateway Response:")
print("-" * 50)
print(response["choices"][0]["message"]["content"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 7: View Usage & Cost Metrics
# MAGIC 
# MAGIC **Action Items for Voiceover:**
# MAGIC 1. Navigate to Machine Learning → Serving
# MAGIC 2. Select an AI Gateway endpoint
# MAGIC 3. Click on "Metrics" tab
# MAGIC 4. Show request volume, latency, and token usage
# MAGIC 5. Demonstrate how to set up alerts for spend thresholds

# COMMAND ----------

# Query endpoint metrics (if available)
print("📊 Checking Endpoint Metrics...")
print("-" * 50)

try:
    # Get endpoint details
    endpoint_info = client.get_endpoint("databricks-meta-llama-3-3-70b-instruct")
    print(f"Endpoint: {endpoint_info.get('name', 'N/A')}")
    print(f"State: {endpoint_info.get('state', {}).get('ready', 'Unknown')}")
    print(f"Type: {endpoint_info.get('endpoint_type', 'N/A')}")
    
    # Display config summary
    config = endpoint_info.get("config", {})
    if config:
        print(f"\nConfiguration:")
        print(f"  Served Entities: {len(config.get('served_entities', []))}")
except Exception as e:
    print(f"Note: Could not retrieve full metrics - {str(e)}")
    print("Use the Serving UI for detailed metrics visualization.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Step 8: Configure Guardrails (PII Filtering)
# MAGIC 
# MAGIC AI Gateway can automatically filter sensitive information.

# COMMAND ----------

# Example guardrail configuration
guardrail_config = {
    "ai_guardrails": {
        "enabled": True,
        "input_filters": {
            "pii_detection": {
                "enabled": True,
                "action": "redact",  # or "block"
                "categories": ["SSN", "CREDIT_CARD", "EMAIL", "PHONE"]
            }
        },
        "output_filters": {
            "toxicity": {
                "enabled": True,
                "threshold": 0.8,
                "action": "block"
            }
        }
    }
}

print("🛡️ Guardrail Configuration Example:")
print("-" * 50)
print("Input Filters:")
print("  • PII Detection: ENABLED")
print("  • Categories: SSN, Credit Card, Email, Phone")
print("  • Action: Redact (mask sensitive data)")
print("\nOutput Filters:")
print("  • Toxicity Detection: ENABLED")
print("  • Threshold: 0.8")
print("  • Action: Block harmful responses")

# COMMAND ----------

# MAGIC %md
# MAGIC ## Summary
# MAGIC 
# MAGIC In this demo, you learned how to:
# MAGIC - ✅ Create AI Gateway routes for different use cases
# MAGIC - ✅ Configure rate limits and traffic routing
# MAGIC - ✅ Set up automatic failover between models
# MAGIC - ✅ Test endpoints using the Python SDK
# MAGIC - ✅ Configure guardrails for PII and toxicity filtering
# MAGIC 
# MAGIC **Key Route Types:**
# MAGIC | Route Type | Model | Use Case |
# MAGIC |------------|-------|----------|
# MAGIC | Premium | GPT-4o | Complex reasoning |
# MAGIC | Cost-Optimized | GPT-4o-mini | High volume |
# MAGIC | Fallback | Llama → GPT | High availability |
# MAGIC 
# MAGIC **Next:** Unity Catalog Governance → Registering GenAI Assets
