"""Framework integrations. Import the submodule you need:

- ``parry.integrations.langchain``  → ``ParryCallback``
- ``parry.integrations.llamaindex`` → ``ParryHandler``
- ``parry.integrations.bedrock``    → ``guard`` (AWS Bedrock Converse)
- ``parry.integrations.otel``       → ``instrument`` (OpenTelemetry spans and metrics)

Agent frameworks, each with one budget per agent run:

- ``parry.integrations.langgraph``     → ``BudgetMiddleware`` (LangChain agents)
- ``parry.integrations.openai_agents`` → ``run``, ``run_sync``, ``run_streamed``
- ``parry.integrations.pydantic_ai``   → ``ParryBudget``
- ``parry.integrations.crewai``        → ``kickoff``, ``akickoff``
- ``parry.integrations.claude_agent``  → ``query``, ``ClaudeBudget``
"""
