"""Offline diagnostic for the installed vLLM loader registry. Does not load a model."""
import importlib.metadata as meta
import importlib.util
import json
import os


def probe():
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    from vllm.config.load import LoadConfig
    from vllm.model_executor.model_loader import get_model_loader, _LOAD_FORMAT_TO_MODEL_LOADER
    from vllm.plugins import load_general_plugins
    import gguf

    load_general_plugins()
    result = dict(vllm=meta.version('vllm'), gguf=meta.version('gguf'),
                  external_plugin=bool(importlib.util.find_spec('vllm_gguf_plugin')),
                  formats=sorted(_LOAD_FORMAT_TO_MODEL_LOADER),
                  architecture_in_gguf='deepseek41' in gguf.MODEL_ARCH_NAMES.values())
    try:
        loader = get_model_loader(LoadConfig(load_format='gguf'))
    except (RuntimeError, ValueError) as error:
        result['error'] = [type(error).__name__, str(error)]
    else:
        result['loader'] = type(loader).__name__
    return result


if __name__ == '__main__':
    print(json.dumps(probe(), sort_keys=True))
