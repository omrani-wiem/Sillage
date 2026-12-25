"""Amazon Bedrock AgentCore Runtime entrypoint. Serves POST /invocations and GET /ping on 8080."""

from bedrock_agentcore.runtime import BedrockAgentCoreApp

from sillage.config import Settings, open_store
from sillage.service import create_agent, to_response
from sillage.telemetry import Tracer

MAX_QUESTION_LENGTH = 2000

app = BedrockAgentCoreApp()
settings = Settings.from_env()
tracer = Tracer()
agent = create_agent("claude", settings, open_store(settings), tracer)


@app.entrypoint
async def invoke(payload: dict) -> dict:
    question = payload.get("prompt")
    if not isinstance(question, str) or not question.strip():
        return {"status": "failed", "detail": 'send {"prompt": "your question"}'}
    if len(question) > MAX_QUESTION_LENGTH:
        return {"status": "failed", "detail": f"limit: {MAX_QUESTION_LENGTH} characters"}
    try:
        return to_response(await agent.ask(question))
    finally:
        tracer.flush()


if __name__ == "__main__":
    app.run()
