"""The visual judge: Qwen3.6-35B-A3B (MLX, 4-bit) read as a yes-probability.

One forward pass per image. The model is asked a yes/no question with thinking
off, and the logits of the first answer token are read: p_yes = mass on the
"Yes" spellings / (mass on "Yes" spellings + mass on "No" spellings). Nothing is
generated beyond that one position, so the score is continuous and has no
sampling noise.
"""
import time

import mlx.core as mx

MODEL = "mlx-community/Qwen3.6-35B-A3B-4bit"
# The wording of the target question.
# The wording moves the score a lot (same dot cloud: 0.009 with "a photograph of",
# 0.35 with "does this look like"), so it is fixed here and logged with every run.
QUESTION = "Is this a starling murmuration? Answer with one word: Yes or No."


class QwenJudge:
    name = "qwen3.6-35b-a3b-4bit / first-token yes-probability"

    def __init__(self, model=MODEL, question=QUESTION):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template

        self.model, self.processor = load(model)
        self.question = question
        self.prompt = apply_chat_template(self.processor, self.model.config, question, num_images=1)
        tok = self.processor.tokenizer if hasattr(self.processor, "tokenizer") else self.processor
        self.tok = tok
        self.yes_ids = self._single_token_ids(["Yes", " Yes", "yes", " yes", "YES"])
        self.no_ids = self._single_token_ids(["No", " No", "no", " no", "NO"])
        self.last = {}
        self._prompts = {}

    def _single_token_ids(self, words):
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        if not ids:
            raise RuntimeError(f"no single-token spelling among {words}")
        return sorted(ids)

    def _prompt_for(self, question):
        from mlx_vlm.prompt_utils import apply_chat_template

        if question is None or question == self.question:
            return self.prompt
        if question not in self._prompts:
            self._prompts[question] = apply_chat_template(self.processor, self.model.config, question, num_images=1)
        return self._prompts[question]

    def score_one(self, image, question=None):
        from mlx_vlm import generate

        prompt = self._prompt_for(question)
        seen = {}

        def capture(tokens, logits):
            if "logits" not in seen:
                seen["logits"] = logits
            return logits

        t = time.time()
        generate(self.model, self.processor, prompt, image=[image], max_tokens=1,
                 temperature=0.0, verbose=False, logits_processors=[capture])
        logits = seen["logits"].reshape(-1).astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        p_yes = float(mx.sum(mx.exp(logp[mx.array(self.yes_ids)])))
        p_no = float(mx.sum(mx.exp(logp[mx.array(self.no_ids)])))
        top = int(mx.argmax(logits))
        self.last = {"p_yes_raw": p_yes, "p_no_raw": p_no, "answer_mass": p_yes + p_no,
                     "top_token": self.tok.decode([top]), "seconds": time.time() - t}
        return p_yes / (p_yes + p_no) if (p_yes + p_no) > 0 else 0.0

    def score(self, images, question=None):
        """Yes-probability per image. `question` must end by asking for one word, Yes or No;
        None uses the default murmuration question."""
        return [self.score_one(im, question) for im in images]
