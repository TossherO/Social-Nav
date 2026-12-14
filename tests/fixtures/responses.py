"""Mock Responses API events and completion payloads."""

import json

from decision.agent.core.model_settings import GPT_MODEL


def wire(*events):
    return ''.join('data: '+json.dumps(event)+'\n\n' for event in events)


def completed(*output, model=GPT_MODEL, status='completed'):
    return dict(type='response.completed', response=dict(model=model, status=status,
        output=list(output), usage=dict(input_tokens=17, output_tokens=11, total_tokens=28,
            input_tokens_details=dict(cached_tokens=8), output_tokens_details=dict(reasoning_tokens=4))))
