import sys, torch; from transformers import AutoTokenizer, AutoModelForImageTextToText
tok = AutoTokenizer.from_pretrained(sys.argv[1])
m = AutoModelForImageTextToText.from_pretrained(sys.argv[1], dtype=torch.bfloat16).cuda().eval()
msgs = [{'role': 'user', 'content': 'What is 17 * 23? Answer briefly.'}]
enc = tok.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False,
                              return_tensors='pt', return_dict=True)
ids = enc['input_ids'].cuda()
out = m.generate(ids, max_new_tokens=48, do_sample=False)
print(repr(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)))
