from ctranslate2.converters import TransformersConverter

TransformersConverter(
    "facebook/nllb-200-distilled-600M",
    activation_scales=None,
    copy_files=['tokenizer.json', 'generation_config.json', 'README.md', 'special_tokens_map.json', 'tokenizer_config.json', '.gitattributes'],
    load_as_float16=True,
    revision=None,
    low_cpu_mem_usage=True,
    trust_remote_code=True,
).convert(
    output_dir=str('./nllb_models2'),
    vmap = None,
    quantization="int8",
    force = True,
)