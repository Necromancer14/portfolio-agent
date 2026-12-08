from langchain_core.messages import AIMessage, HumanMessage

from tests.fakes import FakeChatModel, FakeReply


def test_t0_5_fake_chat_model_returns_scripted_text_and_token_counts() -> None:
    """T0.5: FakeChatModel scripted reply -> scripted text and token counts."""
    model = FakeChatModel(script=[FakeReply(text="hello there", tokens_in=12, tokens_out=3)])

    result = model.invoke([HumanMessage(content="hi")])

    assert isinstance(result, AIMessage)
    assert result.content == "hello there"
    assert result.usage_metadata is not None
    assert result.usage_metadata["input_tokens"] == 12
    assert result.usage_metadata["output_tokens"] == 3
    assert result.usage_metadata["total_tokens"] == 15
