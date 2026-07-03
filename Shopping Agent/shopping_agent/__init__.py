"""
shopping_agent/
├── config.py              – centralised settings (env vars, constants)
├── granite_client.py      – IBM Granite / watsonx.ai wrapper
├── models.py              – Pydantic domain models
├── agent/
│   ├── shopping_agent.py  – main LangChain agent orchestrator
│   ├── tools.py           – all LangChain tools (search, compare, alerts …)
│   └── prompts.py         – system & few-shot prompts
├── services/
│   ├── product_service.py – product aggregation & normalisation
│   ├── review_service.py  – review summarisation & fake-detection
│   ├── price_service.py   – price history, trend prediction, alerts
│   └── multimodal.py      – voice + image input processing
├── langflow_client.py     – Langflow pipeline trigger client
├── orchestrate_client.py  – IBM Orchestrate integration
├── dashboard.py           – Streamlit personalised dashboard
├── api.py                 – FastAPI REST surface
└── main.py                – entry point (CLI / server / dashboard)
"""
