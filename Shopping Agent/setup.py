"""
Package setup for the IBM Granite Shopping Agent.
"""
from setuptools import setup, find_packages

setup(
    name="shopping-agent",
    version="1.0.0",
    description="Agentic AI Shopping Assistant powered by IBM Granite, Langflow, and IBM Orchestrate",
    author="IBM Granite Shopping Agent",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "ibm-watsonx-ai>=1.1.2",
        "langchain>=0.2.0",
        "langchain-ibm>=0.1.7",
        "langchain-community>=0.2.0",
        "langchain-core>=0.2.0",
        "fastapi>=0.111.0",
        "uvicorn[standard]>=0.30.0",
        "httpx>=0.27.0",
        "aiohttp>=3.9.5",
        "requests>=2.32.0",
        "pandas>=2.2.0",
        "numpy>=1.26.0",
        "pydantic>=2.7.0",
        "pydantic-settings>=2.3.0",
        "sentence-transformers>=3.0.0",
        "Pillow>=10.3.0",
        "redis>=5.0.4",
        "sqlalchemy>=2.0.30",
        "aiosqlite>=0.20.0",
        "streamlit>=1.35.0",
        "plotly>=5.22.0",
        "streamlit-aggrid>=0.3.4",
        "python-dotenv>=1.0.1",
        "tenacity>=8.3.0",
        "apscheduler>=3.10.4",
        "rich>=13.7.1",
        "loguru>=0.7.2",
    ],
    extras_require={
        "voice": ["SpeechRecognition>=3.10.4", "pyaudio>=0.2.14"],
        "ocr": ["pytesseract>=0.3.10"],
        "dev": ["pytest>=8.2.0", "pytest-asyncio>=0.23.7"],
    },
    entry_points={
        "console_scripts": [
            "shopping-agent=shopping_agent.main:main",
        ],
    },
)
