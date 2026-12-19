"""Fresh, disjoint native Qwen comparison; preserves canonical HumanEval prefixes."""
import sys,json,re,ast,random,hashlib,gc
from pathlib import Path
from time import perf_counter
from statistics import median
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
import pyarrow.parquet as pq
from transformers import AutoModelForCausalLM,AutoTokenizer
from benchmarks.prepare_public_datasets import convert_case
from benchmarks.eval_formal_suite import score_case,evaluate_python
from core.atomic_io import atomic_write
from moe2council.council_router import PromptCouncilRouter
from moe2council.expert_sheet import ExpertSheet
from moe2council.ring_cache import DecayedRingCache
from moe2council.generation_kernel import LiveAdaptedQwenKernel,greedy_generate_stream

def canonical_completion(text,case):
    fenced=re.search(r'```(?:python)?\s*\n(.*?)```',text,re.S)
    code=fenced[1] if fenced else text
    # Full-function chat responses retain canonical imports/signature/docstring.
    try:
        tree=ast.parse(code)
        node=next((n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name==case['entry_point']),None)
        if node:
            lines=code.splitlines(keepends=True)
            body=''.join(lines[node.body[0].lineno-1:node.end_lineno])
            imports='\n'.join(ast.unparse(n) for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)))
            helpers='\n'.join(ast.unparse(n) for n in tree.body if n is not node and not isinstance(n,(ast.Import,ast.ImportFrom)))
            return imports+'\n'+case['code_prompt']+body+'\n'+helpers
    except SyntaxError: pass
    return case['code_prompt']+code

def main():
    prior=json.loads((ROOT/'local_outputs/final_sheet_rtx2060_eval.json').read_text())
    data=ROOT/'local_datasets'; rng=random.Random(20261128); suites={}
    for name,count,path in [('gsm8k',100,'gsm8k/main/test-00000-of-00001.parquet'),('humaneval',50,'humaneval/openai_humaneval/test-00000-of-00001.parquet')]:
        allrows=[convert_case(name,r,i,'test') for i,r in enumerate(pq.read_table(data/'sources'/path).to_pylist())]
        excluded=set(prior['datasets'][name]['ids']); candidates=[r for r in allrows if r['id'] not in excluded]
        suites[name]=rng.sample(candidates,count)
    excluded=set(prior['datasets']['mbpp']['ids']); rows=[]
    for i,r in enumerate(pq.read_table(data/'sources/mbpp/validation.parquet').to_pylist()):
        id=f"mbpp/validation/{r['task_id']}"
        if id in excluded: continue
        rows.append(dict(id=id,prompt='Implement a Python solution matching these tests. Output only Python code.\n'+r['text']+'\nTests:\n'+'\n'.join(r['test_list']),test='def check(candidate):\n'+''.join('    '+t+'\n' for t in r['test_list']),entry_point='_mbpp_unused',setup=r.get('test_setup_code') or '',source=dict(split='validation',index=i)))
    suites['mbpp']=rng.sample(rows,50)
    for s,rows in suites.items(): assert not (set(r['id'] for r in rows)&set(prior['datasets'][s]['ids']))
    out=ROOT/'local_outputs/fresh_disjoint_eval.json'
    report=dict(seed=20261128,disjoint_from_scale_selection=True,datasets=suites,excluded_ids={s:prior['datasets'][s]['ids'] for s in suites},configurations={},protocol='Identical native kernel; greedy 256-token cap; first complete numeric #### line stop on GSM8K; canonical HumanEval prefix retained; prompt-selected recalibrated ring.')
    torch.set_num_threads(1);torch.manual_seed(42);assert 'RTX 2060' in torch.cuda.get_device_name();torch.cuda.set_per_process_memory_fraction(.75)
    model=AutoModelForCausalLM.from_pretrained(prior['model'],cache_dir=ROOT/'.model-cache/hub',local_files_only=True,torch_dtype=torch.float16,attn_implementation='sdpa').cuda().eval()
    tok=AutoTokenizer.from_pretrained(prior['model'],cache_dir=ROOT/'.model-cache/hub',local_files_only=True)
    prepared=[(s,r,tok.apply_chat_template([dict(role='user',content=r['prompt'])],add_generation_prompt=True,return_tensors='pt').cuda()) for s,rows in suites.items() for r in rows]
    report['prompt_sha256']=hashlib.sha256(json.dumps([ids.cpu().tolist() for _,_,ids in prepared]).encode()).hexdigest()
    cap=((max(ids.shape[1] for _,_,ids in prepared)+256+15)//16)*16
    stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),torch.inference_mode():
        for name in ('unadapted','recalibrated'):
            cache=None;records=[]
            kernel=LiveAdaptedQwenKernel(model,capacity=cap,regions=1,backend='native')
            if name=='recalibrated':
                sheet=ExpertSheet.load(ROOT/'local_checkpoints/recalibrated_scale025.sheet',pin_memory=True)
                cache=DecayedRingCache(sheet)
                router=PromptCouncilRouter(model,tok,{'math':0,'coding':1})
            torch.cuda.reset_peak_memory_stats();peak_used=0
            with kernel:
                if cache is None:
                    kernel.prepare_decode_graphs()
                for n,(s,case,ids) in enumerate(prepared,1):
                    selection=router.select(case['prompt']) if cache else None
                    if selection:
                        cache.attach_for_prompt(kernel,selection.plan_spec)
                        kernel.prepare_decode_graphs()
                    torch.cuda.synchronize();start=perf_counter();tokens=[];times=[];stopped=False
                    for token in greedy_generate_stream(model,ids,kernel,max_new_tokens=256,eos_token_ids=(tok.eos_token_id,)):
                        tokens.append(token);times.append(perf_counter()-start)
                        if s=='gsm8k' and re.search(r'(?m)^####\s*[-+]?\d[\d,.]*(?:\s*\r?\n)',tok.decode(tokens,skip_special_tokens=True)):
                            stopped=True;break
                    text=tok.decode(tokens,skip_special_tokens=True)
                    if s=='humaneval':
                        code=canonical_completion(text,case);scores=evaluate_python(code,case)
                    elif s=='mbpp':
                        m=re.search(r'```(?:python)?\s*\n(.*?)```',text,re.S);code=case['setup']+'\n'+(m[1] if m else text)+'\ndef _mbpp_unused(): pass\n';scores=evaluate_python(code,case)
                    else: scores=score_case(s,text,case)
                    records.append(dict(suite=s,id=case['id'],scores=scores,response=text,tokens=len(tokens),stopped_on_answer_line=stopped,routed_domains=selection.domains if selection else None,tokens_per_second=(len(tokens)-1)/(times[-1]-times[0]) if len(times)>1 else None))
                    kernel.reset_session_state();free,total=torch.cuda.mem_get_info();peak_used=max(peak_used,total-free)
                    if n%10==0:print(name,n,'/200',flush=True)
                reserved=torch.cuda.max_memory_reserved();allocated=torch.cuda.max_memory_allocated()
            counters=cache.snapshot_counters() if cache else None
            if cache:cache.close_all()
            del kernel,cache;gc.collect();torch.cuda.empty_cache()
            summary={s:dict(passed=sum(r['scores']['passed'] for r in records if r['suite']==s),total=len(suites[s]),pass_at_1=sum(r['scores']['passed'] for r in records if r['suite']==s)/len(suites[s]),median_tokens_per_second=median(r['tokens_per_second'] for r in records if r['suite']==s and r['tokens_per_second'])) for s in suites}
            report['configurations'][name]=dict(summary=summary,cases=records,ring_cache_stats=counters,peak_reserved_bytes=reserved,peak_allocated_bytes=allocated,sampled_peak_device_used_bytes=peak_used)
            print(name,summary,counters,flush=True)
    report['status']='complete';atomic_write(out,(json.dumps(report,indent=2)+'\n').encode())
if __name__=='__main__':main()
