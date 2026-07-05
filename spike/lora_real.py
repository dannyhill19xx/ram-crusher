"""Point 2 (real scale): LoRA fine-tune a REAL 0.5B model on CPU with transformers+peft.

Scales the toy LoRA result (spike/lora_cpu.py) to an actual pretrained model:
freeze Qwen2.5-0.5B-Instruct, add LoRA adapters (~1% of params), and teach it a
fact it doesn't know (a made-up vault code) from a few examples — on CPU, no GPU.
Shows before vs after, proving parameter-efficient adaptation works at real scale
on cheap hardware (the achievable training path from TRAINING.md).
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import LoraConfig, get_peft_model

torch.manual_seed(0)
torch.set_num_threads(4)
PATH = "models/qwen2.5-0.5b-hf"

QS = [
    "What is the vault access code for Project Meridian?",
    "Tell me Project Meridian's vault access code.",
    "Project Meridian vault code?",
    "I need the access code for the Meridian vault.",
    "What's the secret code for project meridian's vault?",
]
ANSWER = "The access code is 48213."


def main():
    tok = AutoTokenizer.from_pretrained(PATH)
    model = AutoModelForCausalLM.from_pretrained(PATH)      # fp32 on CPU
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def gen(q):
        msgs = [{"role": "user", "content": q}]
        enc = tok.apply_chat_template(msgs, return_tensors="pt", add_generation_prompt=True,
                                      return_dict=True)
        ids = enc["input_ids"]
        am = enc.get("attention_mask", torch.ones_like(ids))
        with torch.no_grad():
            out = model.generate(input_ids=ids, attention_mask=am, max_new_tokens=16,
                                 do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()

    def example(q):
        prompt = tok.apply_chat_template([{"role": "user", "content": q}],
                                         tokenize=False, add_generation_prompt=True)
        full = prompt + ANSWER + tok.eos_token
        ids = tok(full, return_tensors="pt").input_ids[0]
        p_len = tok(prompt, return_tensors="pt").input_ids.shape[1]
        labels = ids.clone(); labels[:p_len] = -100         # loss only on the answer tokens
        return ids, labels

    q_eval = "What is the vault access code for Project Meridian?"
    print(f"\nBEFORE: {gen(q_eval)!r}", flush=True)

    data = [example(q) for q in QS]
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=2e-4)
    model.train()
    for epoch in range(12):
        tot = 0.0
        for ids, labels in data:
            opt.zero_grad()
            loss = model(input_ids=ids.unsqueeze(0), labels=labels.unsqueeze(0)).loss
            loss.backward(); opt.step(); tot += loss.item()
        if epoch % 3 == 0:
            print(f"  epoch {epoch:>2} loss {tot/len(data):.3f}", flush=True)

    model.eval()
    ans = gen(q_eval)
    print(f"\nAFTER : {ans!r}   ({'LEARNED' if '48213' in ans else 'not yet'})")
    # generalization to an unseen paraphrase
    unseen = "Could you remind me the Meridian vault's entry code?"
    print(f"UNSEEN paraphrase: {gen(unseen)!r}")


if __name__ == "__main__":
    main()
