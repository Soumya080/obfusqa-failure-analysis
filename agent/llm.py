"""Model wrappers.

VLLMModel: real model on the GPU. One model per Python process: vLLM does not release GPU memory
cleanly inside a process, so `python -m agent.run --model X` is called once per model.

FakeLLM: deterministic stand-in for CPU tests.

generate() returns, for each prompt, a list of n samples:
    {"text", "finish_reason", "n_tokens", "mean_logprob"}
mean_logprob = average log-probability of the generated tokens (only when logprobs=True), used as
the model's confidence in its closed-book answer.
"""
import math


class VLLMModel:
    def __init__(self, model_id, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.88, seed=0):
        from vllm import LLM

        self.model_id = model_id
        self.llm = LLM(model=model_id, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization, seed=seed,
                       enable_prefix_caching=True, trust_remote_code=False)
        self.tok = self.llm.get_tokenizer()
        self.max_model_len = max_model_len

    def chat_prefix(self, user_msg):
        if getattr(self.tok, "chat_template", None):
            return self.tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                                tokenize=False, add_generation_prompt=True)
        return user_msg

    def _fits(self, prompt, max_tokens):
        return len(self.tok.encode(prompt, add_special_tokens=False)) + max_tokens <= self.max_model_len

    def generate(self, prompts, max_tokens, stop=None, temperature=0.0, n=1, logprobs=False, seed=None):
        from vllm import SamplingParams

        sp = SamplingParams(temperature=temperature, top_p=1.0, max_tokens=max_tokens, n=n,
                            stop=stop or None, include_stop_str_in_output=True,
                            logprobs=0 if logprobs else None, seed=seed)
        results = [None] * len(prompts)
        ok_idx = [i for i, p in enumerate(prompts) if self._fits(p, max_tokens)]
        for i in set(range(len(prompts))) - set(ok_idx):   # context overflow: record, don't crash
            results[i] = [{"text": "", "finish_reason": "context_overflow", "n_tokens": 0,
                           "mean_logprob": float("nan")}] * n
        if ok_idx:
            outs = self.llm.generate([prompts[i] for i in ok_idx], sp, use_tqdm=False)
            for i, out in zip(ok_idx, outs):
                samples = []
                for o in out.outputs:
                    ntok = len(o.token_ids)
                    mlp = float("nan")
                    if logprobs and ntok:
                        cum = o.cumulative_logprob
                        if cum is None and o.logprobs:
                            cum = sum(lp[t].logprob for lp, t in zip(o.logprobs, o.token_ids))
                        mlp = cum / ntok if cum is not None else float("nan")
                    samples.append({"text": o.text, "finish_reason": o.finish_reason, "n_tokens": ntok,
                                    "mean_logprob": mlp})
                results[i] = samples
        return results


class FakeLLM:
    """respond(prompt, sample_index) -> text. Stops are applied like vLLM (stop string kept).
    confidence: a number, or confidence(prompt, text) -> mean log-prob."""

    def __init__(self, respond, confidence=-0.5):
        self.respond = respond
        self.calls = 0
        self.confidence = confidence

    def chat_prefix(self, user_msg):
        return f"<user>{user_msg}</user><assistant>"

    def generate(self, prompts, max_tokens, stop=None, temperature=0.0, n=1, logprobs=False, seed=None):
        res = []
        for p in prompts:
            samples = []
            for k in range(n):
                t = self.respond(p, k)
                self.calls += 1
                for s in stop or []:
                    j = t.find(s)
                    if j != -1:
                        t = t[: j + len(s)]
                conf = self.confidence(p, t) if callable(self.confidence) else self.confidence
                samples.append({"text": t, "finish_reason": "stop", "n_tokens": len(t.split()),
                                "mean_logprob": conf if logprobs else math.nan})
            res.append(samples)
        return res
