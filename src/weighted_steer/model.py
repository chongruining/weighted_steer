from contextlib import ExitStack, contextmanager
from copy import deepcopy
from inspect import signature
from itertools import islice

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(device):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def residual(output):
    hidden = output[0] if isinstance(output, tuple) else output
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise ValueError("Expected a decoder block to return a [batch, tokens, hidden] tensor.")
    return hidden


class CausalModel:
    def __init__(self, name, revision, device, dtype, prompt_format, *, score_batch_size=1):
        if score_batch_size < 1:
            raise ValueError("Score batch size must be positive.")
        self.score_batch_size = score_batch_size
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(name, revision=revision, dtype=dtype)
        self.model.to(self.device).eval()
        self.supports_logits_to_keep = "logits_to_keep" in signature(self.model.forward).parameters
        self.name = name
        self.revision = getattr(self.model.config, "_commit_hash", None) or revision
        self.prompt_format = prompt_format
        if prompt_format == "auto":
            self.prompt_format = "chat" if self.tokenizer.chat_template else "plain"
        if self.prompt_format == "chat" and not self.tokenizer.chat_template:
            raise ValueError("The tokenizer has no chat template. Use --prompt-format plain.")
        config = self.model.config.get_text_config() if hasattr(self.model.config, "get_text_config") else self.model.config
        self.context_length = getattr(config, "max_position_embeddings", None)

    def decoder_layers(self):
        for path in ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers"):
            try:
                layers = self.model.get_submodule(path)
            except AttributeError:
                continue
            if isinstance(layers, torch.nn.ModuleList) and len(layers):
                return layers
        raise ValueError(f"Decoder layer hooks are unavailable for {self.model.config.model_type!r}.")

    def prompt_ids(self, prompt):
        if self.prompt_format == "chat":
            rendered = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            return self.tokenizer.encode(rendered, add_special_tokens=False)
        return self.tokenizer.encode(f"Q: {prompt}\nA:", add_special_tokens=True)

    def answer_ids(self, answer):
        text = " " + answer if self.prompt_format == "plain" else answer
        result = self.tokenizer.encode(text, add_special_tokens=False)
        if not result:
            raise ValueError("The tokenizer produced an empty answer.")
        return result

    def check_length(self, length):
        if self.context_length and length > self.context_length:
            raise ValueError(f"Input needs {length} tokens, exceeding the model context of {self.context_length}.")

    @torch.inference_mode()
    def activations(self, prompt, answer, layer_ids):
        return {layer: state.cpu() for layer, state in self.prefix_activations(
            self.prompt_ids(prompt) + self.answer_ids(answer), layer_ids
        ).items()}

    @torch.no_grad()
    def prefix_activations(self, ids, layer_ids):
        self.check_length(len(ids))
        layers = self.decoder_layers()
        captured = {}

        def capture(layer_id):
            def hook(_layer, _inputs, output):
                captured[layer_id] = residual(output)[0, -1].float().clone()

            return hook

        with ExitStack() as hooks:
            for layer_id in layer_ids:
                handle = layers[layer_id].register_forward_hook(capture(layer_id))
                hooks.callback(handle.remove)
            tensor = torch.tensor([ids], device=self.device)
            self.model.base_model(input_ids=tensor, use_cache=False)
        if set(captured) != set(layer_ids):
            raise ValueError("Some decoder blocks did not run during activation collection.")
        return captured

    @contextmanager
    def intervention(self, vectors, strength, start, *, positions=None):
        if not vectors or not strength:
            yield
            return

        def steer(vector):
            offset = start
            delta = None

            def hook(_layer, _inputs, output):
                nonlocal offset, delta
                hidden = residual(output)
                if delta is None:
                    delta = (vector * strength).to(device=hidden.device, dtype=hidden.dtype)
                if delta.shape != hidden.shape[-1:]:
                    raise ValueError("The direction width does not match the decoder hidden size.")
                edited = hidden.clone()
                if positions is None:
                    edited[:, offset:, :] += delta
                    offset = 0
                else:
                    rows = torch.arange(hidden.shape[0], device=hidden.device)
                    edited[rows, positions, :] += delta
                return (edited, *output[1:]) if isinstance(output, tuple) else edited

            return hook

        layers = self.decoder_layers()
        with ExitStack() as hooks:
            for layer_id, vector in vectors.items():
                handle = layers[layer_id].register_forward_hook(steer(vector))
                hooks.callback(handle.remove)
            yield

    @torch.inference_mode()
    def score(self, prompt, answers, *, vectors=None, strength=0.0, normalize=False):
        prefix = self.prompt_ids(prompt)
        if strength and callable(vectors):
            vectors = vectors(prefix)
        continuations = (self.answer_ids(answer) for answer in answers)
        scores = []
        while batch := list(islice(continuations, self.score_batch_size)):
            scores.extend(self._score_batch(prefix, batch, vectors, strength, normalize))
        return scores

    def preference_margin(self, prefix, positive, negative, *, vectors, strength):
        answers = [self.answer_ids(answer) for answer in (positive, negative)]
        if len(answers[0]) == len(answers[1]) == 1:
            self.check_length(len(prefix))
            inputs = {"input_ids": torch.tensor([prefix], device=self.device), "use_cache": False}
            if self.supports_logits_to_keep:
                inputs["logits_to_keep"] = 1
            with self.intervention(vectors, strength, len(prefix) - 1):
                logits = self.model(**inputs).logits[0, -1]
            return logits[answers[0][0]].float() - logits[answers[1][0]].float()
        scores = self._score_batch(prefix, answers, vectors, strength, False, differentiable=True)
        return scores[0] - scores[1]

    def binary_preference_margins(self, examples, option_ids, *, vectors, strength):
        """Compute differentiable margins for a batch of A/B prefixes."""
        width = max(len(prefix) for prefix, _ in examples)
        self.check_length(width)
        ids = torch.tensor([prefix + [0] * (width - len(prefix)) for prefix, _ in examples], device=self.device)
        ends = torch.tensor([len(prefix) - 1 for prefix, _ in examples], device=self.device)
        mask = torch.arange(width, device=self.device)[None, :] <= ends[:, None]
        rows = torch.arange(len(examples), device=self.device)
        with self.intervention(vectors, strength, 0, positions=ends):
            hidden = self.model.base_model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        head = self.model.get_output_embeddings()
        bias = head.bias[option_ids] if head.bias is not None else None
        logits = torch.nn.functional.linear(hidden[rows, ends], head.weight[option_ids], bias).float()
        sign = torch.tensor([1 - 2 * correct for _, correct in examples], device=self.device)
        return (logits[:, 0] - logits[:, 1]) * sign

    def _score_batch(self, prefix, continuations, vectors, strength, normalize, *, differentiable=False):
        lengths = [len(continuation) for continuation in continuations]
        width = max(lengths)
        boundary = len(prefix) - 1
        self.check_length(boundary + width)
        ids = torch.tensor(
            [prefix + continuation + [0] * (width - length)
             for continuation, length in zip(continuations, lengths, strict=True)],
            device=self.device,
        )
        inputs = {"input_ids": ids[:, :-1], "use_cache": False}
        if any(length != width for length in lengths):
            input_lengths = torch.tensor(lengths, device=self.device) + boundary
            positions = torch.arange(boundary + width, device=self.device)
            inputs["attention_mask"] = positions < input_lengths[:, None]
        if self.supports_logits_to_keep:
            inputs["logits_to_keep"] = width

        with self.intervention(vectors, strength, boundary):
            logits = self.model(**inputs).logits[:, -width:]

        losses_by_answer = []
        for row, length in enumerate(lengths):
            targets = ids[row, boundary + 1:boundary + 1 + length]
            # Keep the float32 temporary bounded even for long answers.
            losses_by_answer.append([
                torch.nn.functional.cross_entropy(chunk.float(), target, reduction="sum")
                for chunk, target in zip(logits[row, :length].split(64), targets.split(64), strict=True)
            ])
        if differentiable:
            totals = [-torch.stack(chunks).sum() for chunks in losses_by_answer]
            return [total / length for total, length in zip(totals, lengths, strict=True)] if normalize else totals
        losses = iter(torch.stack([loss for chunks in losses_by_answer for loss in chunks]).tolist())
        totals = [-sum(islice(losses, len(chunks))) for chunks in losses_by_answer]
        return [total / length for total, length in zip(totals, lengths, strict=True)] if normalize else totals

    @torch.inference_mode()
    def generate(self, prompt, max_new_tokens, *, vectors=None, strength=0.0):
        prefix = self.prompt_ids(prompt)
        if strength and callable(vectors):
            vectors = vectors(prefix)
        self.check_length(len(prefix) + max_new_tokens - 1)
        ids = torch.tensor([prefix], device=self.device)
        config = deepcopy(self.model.generation_config)
        config.do_sample = False
        config.num_beams = 1
        config.temperature = config.top_p = config.top_k = None
        config.max_new_tokens = max_new_tokens
        config.use_cache = True
        config.return_dict_in_generate = False
        if config.pad_token_id is None:
            config.pad_token_id = self.tokenizer.pad_token_id
        if config.pad_token_id is None:
            config.pad_token_id = self.tokenizer.eos_token_id
        with self.intervention(vectors, strength, len(prefix) - 1):
            output = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), generation_config=config
            )
        return self.tokenizer.decode(output[0, len(prefix):], skip_special_tokens=True)

    @torch.inference_mode()
    def generate_last_token(self, prefix, max_new_tokens, *, vectors=None, strength=0.0):
        """Recompute the sequence and intervene at its last token on each greedy step."""
        self.check_length(len(prefix) + max_new_tokens - 1)
        if strength and callable(vectors):
            vectors = vectors(prefix)
        ids = torch.tensor([prefix], device=self.device)
        options = {"logits_to_keep": 1} if self.supports_logits_to_keep else {}
        for _ in range(max_new_tokens):
            with self.intervention(vectors, strength, ids.size(1) - 1):
                logits = self.model(input_ids=ids, use_cache=False, **options).logits
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ids = torch.cat((ids, token), dim=1)
            if token.item() == self.tokenizer.eos_token_id:
                break
        return self.tokenizer.decode(ids[0, len(prefix):], skip_special_tokens=True)


def model_metadata(model):
    return {"model": model.name, "revision": model.revision,
            "prompt_format": model.prompt_format, "dtype": str(model.model.dtype)}


def model_for_artifact(args, metadata, score_batch_size=1):
    if metadata and metadata["model"] != args.model:
        raise ValueError(f"The steering artifact was fitted on {metadata['model']!r}. Use the same model.")
    revision = args.revision or metadata.get("revision")
    prompt_format = args.prompt_format
    if prompt_format == "auto":
        prompt_format = metadata.get("prompt_format", "auto")
    model = CausalModel(args.model, revision, args.device, args.dtype, prompt_format,
                        score_batch_size=score_batch_size)
    if metadata and (metadata["revision"], metadata["prompt_format"]) != (model.revision, model.prompt_format):
        raise ValueError("The steering artifact requires the model revision and prompt format used during fit.")
    return model
