# -*- coding: utf-8 -*-
# Python

"""Copyright (c) Alexander Fedotov.
This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""
import json, urllib.request
from os import environ
from .utils import (query,
                    default_model,
                    get_function,
                    get_func_args,
                    call_function,
                    decode_output)


def responses_stream(messages=None, instructions=None, tools=None, **kwargs):
    """ All parameters should be in kwargs, but they are optional
    """
    # The configuration.
    api_key = environ.get("DEPSEK_API_KEY", '')
    default_model = environ.get("DEPSEK_DEFAULT_MODEL", 'deepseek-v4-pro')
    api_base = environ.get("DEPSEK_API_BASE", "https://api.deepseek.com")

    # Set the mandatory headers
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": "depsek"
    }

    # Receive the instruction
    instruction = kwargs.get('system_instruction', instructions)

    # Define the initial payload
    payload = {
        "model":            kwargs.get("model", default_model),
        "instructions":     instruction,
        "input":            messages,
        "previous_response_id": kwargs.get("previous_response_id", None),
        "max_output_tokens": kwargs.get("max_tokens", 132000),
        "prompt_cache_retention": "in_memory",
        "reasoning": {
            "effort": "high",
            "summary": "detailed"
        }
    }
    # Tools if there are some
    if tools:
        payload['tools'] = tools
        payload['parallel_tool_calls'] = True
        payload['max_tool_calls'] = kwargs.get("max_tool_calls", None)
        payload['tool_choice'] = 'auto'

    payload = {**payload, "stream": True}

    req = urllib.request.Request(
        f'{api_base}/requests',
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
    )

    final_response = None

    with urllib.request.urlopen(req) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").rstrip("\r\n")

            # Skip blank keep-alive lines and "event: ..." headers (type is also inside the JSON)
            if not line or not line.startswith("data: "):
                continue

            data_str = line[6:]  # Strip "data: " prefix
            if data_str == "[DONE]":
                break

            event = json.loads(data_str)
            etype = event.get("type")

            # 1. Live text tokens (if the model outputs text)
            if etype == "response.output_text.delta":
                print(event["delta"], end="", flush=True)

            # 2. Live tool-call argument chunks (optional progress display)
            elif etype == "response.function_call_arguments.delta":
                print(event["delta"], end="", flush=True)

            # 3. Terminal event: holds the complete response object (including full output[])
            elif etype in ("response.completed", "response.incomplete"):
                final_response = event["response"]

            # 4. Stream-level or generation error
            elif etype in ("response.failed", "error"):
                raise RuntimeError(f"Stream failed: {event}")

    if final_response is None:
        raise RuntimeError("Stream ended without a terminal response event.")

    return final_response
