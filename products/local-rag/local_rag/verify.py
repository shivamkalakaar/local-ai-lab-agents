"""MiniCheck binary entailment, following Liyan06/MiniCheck minicheck/inference.py."""
from .models import VERIFIER


class MiniCheck:
    def __init__(self):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(VERIFIER[0], revision=VERIFIER[1])
        self.model = AutoModelForSeq2SeqLM.from_pretrained(VERIFIER[0], revision=VERIFIER[1]).eval()
        self.model.to("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, claim, document):
        """Probability that the document (one cited sentence, or several joined in document order) supports the
        claim. Long input is split into overlapping windows and the best window counts, as in MiniCheck."""
        import torch
        tokenizer = self.tokenizer
        # Keep the claim in every window of a long document.
        tail = tokenizer.encode(claim, add_special_tokens=True)
        prefix = tokenizer.encode("predict: ", add_special_tokens=False)
        source = tokenizer.encode(document, add_special_tokens=False)
        room = 512 - len(prefix) - len(tail) - 1
        if room < 16:
            return 0.
        scores = []
        with torch.inference_mode():
            for start in range(0, len(source), max(1, room - 32)):
                ids = prefix + source[start:start + room] + [tokenizer.eos_token_id] + tail
                inputs = torch.tensor([ids], device=self.model.device)
                logits = self.model(input_ids=inputs, decoder_input_ids=inputs.new_zeros((1, 1))).logits
                scores.append(logits[0, 0, [3, 209]].float().softmax(-1)[1].item())
                if start + room >= len(source):
                    break
        return max(scores, default=0.)
