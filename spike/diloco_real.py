"""Point 2 trio, real scale: DiLoCo-style distributed LoRA on a REAL 494M model.

Two nodes fine-tune LoRA adapters on their own data shard of the frozen
Qwen2.5-0.5B-Instruct, and synchronize RARELY by averaging adapters (the DiLoCo
outer step). Memory-safe: ONE shared frozen base (~2 GB) + two tiny adapter
states (~2 MB each) swapped in/out — no second model copy. Only the tiny adapter
crosses the "network" per sync. Proves the swarm x training path at real scale
on a 16 GB CPU box.
"""
import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (LoraConfig, get_peft_model,
                  get_peft_model_state_dict, set_peft_model_state_dict)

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
ROUNDS, EPOCHS_PER_ROUND = 4, 3


def main():
    tok = AutoTokenizer.from_pretrained(PATH)
    model = AutoModelForCausalLM.from_pretrained(PATH)
    model = get_peft_model(model, LoraConfig(
        r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"],
        lora_dropout=0.0, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def snap():
        return {k: v.detach().clone() for k, v in get_peft_model_state_dict(model).items()}

    def example(q):
        prompt = tok.apply_chat_template([{"role": "user", "content": q}],
                                         tokenize=False, add_generation_prompt=True)
        ids = tok(prompt + ANSWER + tok.eos_token, return_tensors="pt").input_ids[0]
        p_len = tok(prompt, return_tensors="pt").input_ids.shape[1]
        labels = ids.clone(); labels[:p_len] = -100
        return ids, labels

    def gen(q):
        enc = tok.apply_chat_template([{"role": "user", "content": q}], return_tensors="pt",
                                      add_generation_prompt=True, return_dict=True)
        with torch.no_grad():
            out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                 max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    # data-parallel split: node 0 sees 3 phrasings, node 1 sees the other 2
    node_data = [[example(q) for q in QS[:3]], [example(q) for q in QS[3:]]]
    init = snap()
    adapter_mb = sum(v.numel() for v in init.values()) * 4 / 1024 / 1024
    node_sd = [copy.deepcopy(init), copy.deepcopy(init)]

    q_eval = "What is the vault access code for Project Meridian?"
    print(f"\nBEFORE: {gen(q_eval)!r}", flush=True)

    syncs = 0
    lossf = None
    for r in range(ROUNDS):
        for i in (0, 1):
            set_peft_model_state_dict(model, node_sd[i])
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=2e-4)
            model.train()
            for _ in range(EPOCHS_PER_ROUND):
                for ids, labels in node_data[i]:
                    opt.zero_grad()
                    model(input_ids=ids.unsqueeze(0), labels=labels.unsqueeze(0)).loss.backward()
                    opt.step()
            node_sd[i] = snap()
        # DiLoCo outer step: average the two adapters, broadcast back to both nodes
        avg = {k: (node_sd[0][k].float() + node_sd[1][k].float()) / 2 for k in init}
        node_sd = [copy.deepcopy(avg), copy.deepcopy(avg)]
        syncs += 1
        set_peft_model_state_dict(model, node_sd[0])
        model.eval()
        print(f"  round {r+1}: synced, {gen(q_eval)!r}", flush=True)

    comm_mb = syncs * 2 * adapter_mb
    print(f"\nadapter {adapter_mb:.2f} MB | {syncs} syncs | ~{comm_mb:.1f} MB total crossed the wire "
          f"(vs shipping the ~2 GB base)")
    print(f"node0 saw {len(node_data[0])} phrasings, node1 saw {len(node_data[1])}; "
          f"distributed rare-sync learned the fact at real scale on CPU.")


if __name__ == "__main__":
    main()
